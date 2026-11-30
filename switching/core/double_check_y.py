"""Route-2 |Y⟩-version double check: the half-ring-product cat-state four trees H3p2.

The plan/group/offset tables come from a separate design search that is not part of this release; only the
H3p2 parameter set is kept. Cat-state preparation `_cat_prep`, hook sets `_cat_hook_sets`, merge tree
`_cat_merge` and the per-cell registration `apply_cat_ops` are reused from core/double_check.py (the same
functions as the T version's CATM3_Z, unchanged).

Check operators (Y version, Clifford): all 70 data qubits get S in the head slot (the BC7 measurement step),
the check body feeds the cats over 3 steps, and the tail slot (the BC13 round-1 reset step) does S†; the four
cat trees each measure one Pauli product: A1, A2 measure +∏_{r=0..9} Ȳ_r twice; H0 measures +∏_{r=0..4} Ȳ_r
(in-code data 0–34), H1 measures +∏_{r=5..9} Ȳ_r (35–69). Root detectors A1 (stim_ref additionally XORs m0),
A2⊕A1, H0, H1 (basis X, index 0..3), followed by each tree's merged MZ (basis Z). Half-ring products are still
Pauli logical operators, hence measurable (the T version's half H_{X,±Y} would break the cross-half
stabilizers and cannot do this).
  · Feeding (conveyor-3): every data qubit is fed once each by A1, A2 and H_h with step numbers exactly
    {1,2,3}; within a half the data are grouped (11 triples + 1 pair); group i takes the Latin-square role
    L3[(x + off_i) % 3] on tree x (A1, A2, H in turn x = 0, 1, 2), the pair takes R3; workers feed three steps
    in a row, zero idle. Groups and offsets are the solution of a bad-pair-soft-constraint search (weight-4
    combinations n4 = 442, P4 = 4.837e-11).
  · The T version's bad-pair table PIPE_ZFLAG_AVOID is not needed for Y (a Y-version hook needs ≥ 3 more
    faults to become a logical error).
  · The halves must be rings {0..4}/{5..9}: of the 126 5+5 partitions, only this one cuts all 10 cross-half
    ring pairs (the BC7 cx2 triples).
Feedforward: the BC7 first-round X/Z feedforward follows the T version (the same GaugeFix table); when an X
correction lands on data that already had S, emit CY (S X S† = Y), one line per (record, qubit), same format.
A feedforward-free, pure-frame-tracking H3p2n variant has item-by-item identical statistics; not implemented
(optional future work).
stim_ref: each tree's merge root couples only the reference qubits of the rings it measures (all trees = all
10, half trees = that half's 5), after the other operations of the latest root-joining step; twin-column
flipping flips x_r and z_r together, so x_r ⊕ z_r is unchanged — trivial for the Y criterion (no twin_gate).
"""
from __future__ import annotations

from dataclasses import dataclass

from .boundaries import ref_coupler
from .double_check import CAT_PREP_WINDOW, _cat_hook_sets, _cat_merge, _cat_prep, apply_cat_ops
from .timeline import Timeline

#: checks supported for the Y target (only the feedforward-carrying H3p2 is delivered; the feedforward-free
#: H3p2n is optional future work)
Y_CHECKS = ("H3p2",)
#: halves (ring numbers): H0 = rings 0–4, H1 = rings 5–9 (in-code data 0–34 / 35–69)
Y_HALVES = ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9))
#: root detectors (each entry = several trees, XOR of their root MX; the first additionally XORs m0 for
#: stim_ref)
Y_ROOT_DETS = (("A1",), ("A2", "A1"), ("H0",), ("H1",))

# Role tables (each entry = (in-group data index, step)): three-data groups use the Latin square L3,
# two-data groups R3, single data rotates the step number by the offset
L3 = (((0, 1), (1, 2), (2, 3)), ((1, 1), (2, 2), (0, 3)), ((2, 1), (0, 2), (1, 3)))
R3 = (((0, 1), (1, 2)), ((0, 2), (1, 3)), ((1, 1), (0, 3)))

#: H3p2 groups and offsets: a solution of a search over data groupings and Latin-square offsets with a soft
#: constraint on "bad pairs" (pairs of data qubits whose Z/Y errors two further faults can complete to a logical
#: error): the two qubits of a bad pair should not flip the same set of tree roots. The constraint's penalty is 0
#: for this solution.
H3P2_GROUPS = {
    0: [(10, 31, 17), (30, 27, 7), (6, 29, 21), (25, 18, 14), (19, 12, 23), (1, 16, 5), (20, 32, 2), (13, 34, 8),
        (24, 22, 3), (33, 15, 28), (11, 0, 26), (4, 9)],
    1: [(47, 50, 46), (61, 66, 62), (42, 40, 53), (64, 48, 63), (35, 54, 56), (55, 38, 58), (67, 37, 51),
        (59, 52, 49), (36, 41, 44), (39, 69, 45), (57, 68, 60), (43, 65)],
}
H3P2_OFFS = {0: [2, 2, 0, 0, 1, 0, 1, 1, 0, 0, 2, 2], 1: [1, 2, 1, 1, 0, 0, 2, 2, 2, 2, 1, 1]}


def feeds_groups(groups_h: dict, offs: dict | None = None):
    """The four trees share the data groups within a half (1, 2 or 3 data per group); each group occupies one
    worker per tree among A1, A2, H_h (worker numbers k increasing in turn). Returns
    ({tree: [(worker number k, in-code data index, step)]}, [groups])."""
    TRg = ["A1", "A2", "H"]
    bfeeds = {X: [] for X in ("A1", "A2", "H0", "H1")}
    k, groups_all = 0, []
    for h in (0, 1):
        for i, g in enumerate(groups_h[h]):
            groups_all.append(tuple(g))
            o = i if offs is None else offs[h][i]
            for x, X in enumerate(TRg):
                XX = f"H{h}" if X == "H" else X
                if len(g) == 3:
                    bfeeds[XX] += [(k, g[d], t) for d, t in L3[(x + o) % 3]]
                elif len(g) == 2:
                    bfeeds[XX] += [(k, g[d], t) for d, t in R3[(x + o) % 3]]
                else:
                    bfeeds[XX] += [(k, g[0], ((x + o) % 3) + 1)]
                k += 1
    return bfeeds, groups_all


def y_feeds(check: str):
    """Check name → (bfeeds, groups, root detectors)."""
    if check != "H3p2":
        raise ValueError(f"the Y-target check must be one of {Y_CHECKS}")
    bf, groups = feeds_groups(H3P2_GROUPS, H3P2_OFFS)
    return bf, groups, [list(d) for d in Y_ROOT_DETS]


@dataclass
class CatPlanY:
    """The Y-version cat-state schedule table (fields as double_check.CatPlan, plus the TR tree-name list,
    the data-S step map tT, and the root-detector combinations dets). Absolute step numbers as in CatPlan:
    BC7 reset t = −9, CX layer k t = k − 9, measurement step (head slot) t = 0; body 1..B; BC13 round-1 reset
    (tail slot) t = B+1, CX layer k t = B+1+k, measurement t = B+10."""
    ops: dict
    B: int
    cat: list[int]
    roots: dict
    mz_keys: list[str]
    roles: dict
    feeds: dict
    pairs: list
    trees: dict
    first_t: int
    last_t: int
    TR: list
    tT: dict
    dets: list

    def slot(self, t: int, gates: tuple[str, str], out: dict):
        o = self.ops.get(t)
        if not o:
            return None
        return lambda s: apply_cat_ops(s, o, gates, out)


def plan_cat_y(code, lay, cat_base: int, bfeeds: dict, pairs, dets) -> CatPlanY:
    """The H3p2 plan: all data S in the head slot t = 0; cat preparation / hook sets / merge reuse
    double_check's section functions. bfeeds is sorted in place by (worker, step)."""
    TR = list(bfeeds)
    for X in bfeeds:
        bfeeds[X].sort(key=lambda e: (e[0], e[2]))
    tT = {q: 0 for q in range(code.n)}
    old = sorted({a for X in TR for a, _, _ in bfeeds[X]})
    phys = {a: cat_base + i for i, a in enumerate(old)}
    feeds = {X: [(phys[a], q, t) for a, q, t in bfeeds[X]] for X in TR}
    B = max(t for X in TR for _, _, t in feeds[X])
    for X in TR:   # S must precede the first feed
        for _, q, t in feeds[X]:
            assert tT[q] < t
    ops: dict = {}
    busy: dict = {}

    def add(t, kind, item):
        qs = list(item) if kind == "CX" else [item[1]] if kind in ("MX", "MZ") else [item]
        for q in qs:
            if t in busy.setdefault(q, set()):
                raise AssertionError(f"qubit {q} scheduled twice in step {t} ({kind} {item})")
            busy[q].add(t)
        ops.setdefault(t, {}).setdefault(kind, []).append(item)

    for q in range(code.n):
        add(tT[q], "T", lay.data[q])
    trees, roles_out, cat = {}, {}, set()
    for X in TR:
        ws = sorted({a for a, _, _ in feeds[X]})
        cat |= set(ws)
        first = {w: min(t for a, _, t in feeds[X] if a == w) for w in ws}
        last = {w: max(t for a, _, t in feeds[X] if a == w) for w in ws}
        fb = {w: {t for a, _, t in feeds[X] if a == w} for w in ws}
        feeds_of = {w: [(q, t) for a, q, t in feeds[X] if a == w] for w in ws}
        split, join, root, t_root = _cat_prep(ws, first, fb, CAT_PREP_WINDOW - 1)
        hooks = _cat_hook_sets(split, join, feeds_of)
        trees[X] = dict(split=split, join=join, root=root, t_root=t_root, first=first, last=last, hooks=hooks)
    for X in TR:
        tr = trees[X]
        add(tr["t_root"], "RX", tr["root"])
        for t, prs in tr["split"].items():
            for u, v in prs:
                add(t - 1, "R", v)
                add(t, "CX", (u, v))
        for a, q, t in feeds[X]:
            add(t, "CX", (a, lay.data[q]))
    mz_keys = []
    for X in TR:
        tr = trees[X]
        cx, mz, root, rlast = _cat_merge(dict(tr["last"]), tr["hooks"])
        tr.update(mcx=cx, mz=mz, mroot=root, mx=rlast + 1)
        for kk, prs in cx.items():
            for pr in prs:
                add(kk, "CX", pr)
        for ch, kk in mz.items():
            add(kk, "MZ", (f"mz_{ch}", ch))
        add(tr["mx"], "MX", (f"root{X}", root))
        for w in tr["first"]:
            roles_out[w] = f"acc{X}"
        roles_out[root] = f"acc{X}_root"
        medges = [(p_, c) for prs in cx.values() for p_, c in prs]
        tr["hook_cuts"] = [(len(S), len(dmg), sum((a in S) != (b in S) for a, b in medges)) for S, dmg in tr["hooks"]]
        mz_keys += [f"mz_{ch}" for ch in sorted(mz)]
    for q in range(code.n):
        add(B + 1, "Tdag", lay.data[q])
    last_t = max(ops)
    if last_t > B + 10:
        raise ValueError(f"the merge tree does not fit into the BC13 first round (last step {last_t})")
    if min(ops) < -9:
        raise ValueError(f"cat preparation overflows the BC7 round (first step {min(ops)})")
    for t, o in ops.items():                           # within the BC7 round / BC13 first round, only cat qubits may be touched
        if t < 0 or t > B + 1:
            seen = {q for kind, items in o.items() for x in items
                    for q in (x if kind == "CX" else [x[1]] if kind in ("MX", "MZ") else [x])}
            if not seen <= cat:
                raise AssertionError(f"step {t} touched non-cat qubits {sorted(seen - cat)}")
    return CatPlanY(ops=ops, B=B, cat=sorted(cat), roots={X: trees[X]["mroot"] for X in TR}, mz_keys=mz_keys,
                    roles=roles_out, feeds=feeds, pairs=pairs, trees=trees, first_t=min(ops), last_t=last_t,
                    TR=TR, tT=tT, dets=dets)


def plan_y(code, lay, cat_base: int, check: str = "H3p2") -> CatPlanY:
    """Check name → schedule table (ℓ=5, in-code data 0..69)."""
    if code.n != 70:
        raise ValueError("the Y-version H3p2 supports only ℓ=5 (BC(5,7), 70 data qubits)")
    bf, groups, dets = y_feeds(check)
    return plan_cat_y(code, lay, cat_base, bf, groups, dets)


def y_ref_coupling(plan: CatPlanY, refs: list[int]):
    """stim_ref coupling: (absolute step t_c, parallel-slot fill(step), summary). t_c = the maximum over trees
    of the merge roots' cat-joining steps; each tree's root controls only the reference qubits of the rings it
    measures (ring number = in-code index // 7); the trees emit one noiseless CX line each in turn, placed
    after the step's other operations."""
    t_c = max(plan.trees[X]["join"][plan.roots[X]] for X in plan.TR)
    cps, desc = [], {}
    for X in plan.TR:
        rs = sorted({q // 7 for _, q, _ in plan.feeds[X]})
        cps.append(ref_coupler([refs[r] for r in rs])([plan.roots[X]]))
        desc[X] = dict(root=int(plan.roots[X]), rings=rs)

    def fill(s, cps=cps):
        for f in cps:
            f(s)
    return t_c, fill, desc


def emit_cat_detectors_y(tl: Timeline, plan: CatPlanY, out: dict, layer: int, m0: int | None = None) -> None:
    """Layer-2 detectors: the root combinations per plan.dets (basis X, index 0..); afterwards the merged MZ
    (basis Z)."""
    ref = [m0] if m0 is not None else []
    for i, grp in enumerate(plan.dets):
        tl.detector([out[f"root{X}"] for X in grp] + (ref if i == 0 else []), layer, "X", i)
    for j, k in enumerate(plan.mz_keys):
        tl.detector([out[k]], layer, "Z", len(plan.dets) + j)


def emit_feedforward_y(tl: Timeline, lay, gf, recs: dict, s_done: set) -> int:
    """The Y version of double_check.emit_feedforward: when an X correction lands on data that already had S,
    emit CY (S X S† = Y), one line per (record, qubit)."""
    now = tl.num_measurements
    count = 0
    for typ, gate in (("Z", "CX"), ("X", "CZ")):
        for c in gf.pivots:
            qs = gf.rec_fix[c]
            if not qs:
                continue
            k = recs[typ][c] - now
            for q in qs:
                g = "CY" if (gate == "CX" and q in s_done) else gate
                tl.free(f"{g} rec[{k}] {lay.data[q]}")
            count += len(qs)
    return count
