"""dZbar weight 4: the "single-ring Zbar input x 4 circuit faults" accepted-and-wrong mass
(p = 1e-3, uniform, magna true T), computed exactly by class reduction.

The weight-4 term of the paper's wrong-input budget (App. D), built on the repository modules: the
model, the linear classes,
the exact linear necessary condition and measure (Mobius inversion) come from this group's
w4lib.py; the meet-in-the-middle enumeration of type A is w4x.enum_quads with the target hash
G_z (collision condition G_a^G_b^G_z = G_c^G_d instead of G_ab = G_cd); the weight-2 / weight-3
class layers follow zbar123b.py and are recomputed here and checked ring by ring against the
zbar123b.py result passed as --ref.

Types (4 faults F, z = the Zbar_r single fault, whose category is unique). Reduce F by linear
class: drop harmless-class members, cancel members of the same class in pairs, giving the
reduced set R:
  A  |R| = 4: F = 4 distinct non-harmless classes (!= the z class). Collisions
     G_a^G_b^G_c^G_d = G_z -> exact linear necessary condition -> magna decides each.
  B  |R| = 3: F = {h, a, b, c} (h harmless) == {z, a, b, c}: malignant <=> a weight-3 hit, same err.
  C  |R| = 2: F = {h, h', a, b} / {x, x', a, b} (two members of one class x, x not in {a, b}) /
     {a, a', a'', b} (three members of class a) == {z, a, b}: malignant <=> a weight-2 hit.
  |R| <= 1: == {z} or {z, a}; z alone is rejected and weight-1 malignancy is zero (asserted per
     ring), so these are 0.
  "The difference of two members of one class, and any harmless-class member, act as the
  identity" is the same premise w4x's type (c) uses; the gate below (brute force) tests it directly.
Mass: the sum runs over member combinations with pairwise distinct categories (including z's
category) of prod w, w = p/(1-p_cat); dZbar_4 = sum_r w_z * p_none' * sum err * prod w / A0.
  A, B and C3 use the fast path "category sets pairwise disjoint => product" and fall back to
  w4lib.measure when they intersect; C2 sums over all x classes in closed form (the total minus
  the classes whose categories meet those of a or b, which are handled one by one with measure);
  repeated classes divide the ordered combinations by 2! or 3!.
Gate (--gate-ring): take a single-fault subset S (representatives of the A/B/C hits, member
  pairs of one class, harmless members, random single faults); every 4-subset of S with pairwise
  distinct categories, [z, i, j, k, l], goes to magna's brute decision and is compared row by row
  with the reduction rule's prediction (prediction > 0 with brute = 0, or brute > 0 with a different
  prediction, both count as mismatches).
One file per ring, <parts>/ring<r>.json (skipped when present: resumable); --out is written only
once all 10 rings are present. The paper's term is ring 0 times 10 (ring symmetry; see
zbar4_sum.py).

    python -I zbar4.py --tag CATM3_Z --magna <keep-E r2 magna> --meta <r2 meta> --w2 <w2_full.json> \\
        --ref <zbar123b_full.json> --parts <dir> --out <json> [--rings 0,...,9] [--gate-ring 0] [--buckets 4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                               # repository root
sys.path.insert(0, str(HERE))                             # -I mode: the script dir is not on sys.path
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT / "magna_accel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import magna_fast as mf  # noqa: E402
from w4lib import Model, measure  # noqa: E402
from w4x import enum_quads  # noqa: E402

P_INIT = 3.356e-07


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def jl(p):
    return json.loads(Path(p).read_text())


ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--magna", required=True, help="the keep-E r2 base.magna (with the E(p_init) lines)")
ap.add_argument("--meta", required=True)
ap.add_argument("--w2", required=True, help="the same-convention w2 json (A0_used, p_none, weight-1/2 malignant zero)")
ap.add_argument("--ref", required=True, help="the same-convention zbar123b result (weights 1/2/3 checked ring by ring)")
ap.add_argument("--parts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rings", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--buckets", type=int, default=4)
ap.add_argument("--chunk", type=int, default=2_000_000)
ap.add_argument("--eval-batch", type=int, default=500_000)
ap.add_argument("--gate-ring", type=int, default=-1)
ap.add_argument("--gate-seed", type=int, default=7)
ap.add_argument("--gate-nA", type=int, default=15)
ap.add_argument("--gate-nB", type=int, default=8)
ap.add_argument("--gate-nC", type=int, default=8)
ap.add_argument("--gate-random", type=int, default=20)
ap.add_argument("--gate-harmless", type=int, default=6)
ap.add_argument("--verify-members", type=int, default=10)
a = ap.parse_args()
T00 = time.time()
parts = Path(a.parts)
parts.mkdir(parents=True, exist_ok=True)
out = Path(a.out)
assert not out.exists(), f"{out} already exists, refusing to overwrite"


def log(s):
    print(f"[{time.time() - T00:8.1f}s] {s}", flush=True)


meta = jl(a.meta)
M = Model(a.magna, 10)
fc = M.fc
n = fc.n
ring_q = {}
for k, v in meta["roles"].items():
    if v.startswith("d7:"):
        ring_q.setdefault(int(v.split(":")[2][1:]), set()).add(int(k))
zidx = {}
for i in range(n):
    if abs(fc.prob[i] - P_INIT) < 1e-15 and all(p == "Z" for p, _ in fc.paulis[i]):
        qs = {q for _, q in fc.paulis[i]}
        r = [r for r, s in ring_q.items() if s == qs]
        assert len(r) == 1
        zidx[r[0]] = i
assert sorted(zidx) == list(range(10)), zidx
zcats = sorted({int(fc.cat[i]) for i in zidx.values()})
for i in zidx.values():
    assert (fc.cat == fc.cat[i]).sum() == 1, "the noise category of z is not unique"
pn_prime = fc.p_none / float(np.prod(1 - fc.pcat[zcats]))
wz = P_INIT / (1 - P_INIT)
W2 = jl(a.w2)
A0 = W2["A0_used"]
assert W2["w1_n_malignant"] == 0 and W2["w2_n_malignant"] == 0
assert abs(pn_prime - W2["p_none"]) <= 1e-12 * pn_prime
REF = jl(a.ref)
w = fc.prob / (1 - fc.pcat[fc.cat])
cats_all = M.cat_tables()
zcls = {r: int(M.lcls[i]) for r, i in zidx.items()}
for r in zcls:
    assert len(M.members[zcls[r]]) == 1
harm = list(M.harmless)
harm_set = set(harm)
nh = np.array([k for k in range(M.K) if k not in harm_set and k not in set(zcls.values())], np.int64)
Gs = M.G[nh]
o = np.argsort(Gs, kind="stable")
Gsort, pos_sorted = Gs[o], o
others = np.nonzero(~np.isin(np.arange(n), list(zidx.values())))[0]
# per class: the first, second and third power sums of (count, weight) over its categories, and the category set
TOT = np.zeros((M.K, 2))
SQ = np.zeros((M.K, 2))
CU = np.zeros((M.K, 2))
KEYS = []
cat2cls = defaultdict(set)
for k in range(M.K):
    t = cats_all[k]
    V = np.array(list(t.values())) if t else np.zeros((0, 2))
    TOT[k] = V.sum(0)
    SQ[k] = (V ** 2).sum(0)
    CU[k] = (V ** 3).sum(0)
    KEYS.append(frozenset(t.keys()))
    for c in t:
        cat2cls[c].add(k)
P2 = TOT ** 2 - SQ                                      # ordered, category-distinct member pairs of one class
P3 = TOT ** 3 - 3 * TOT * SQ + 2 * CU                   # ordered, category-distinct member triples of one class
nh_mask = np.zeros(M.K, bool)
nh_mask[nh] = True
SP2_nh = P2[nh].sum(0)
log(f"model {M.stats} nh {len(nh)} harmless {len(harm)} p_none' {pn_prime:.6e} A0 {A0:.6e}")


def disjoint(ks):
    return sum(len(KEYS[k]) for k in ks) == len(frozenset().union(*[KEYS[k] for k in ks]))


def meas(cl):
    """Distinct classes (without z): sum over pairwise distinct categories of prod (1, w); z's category
    is unique, so multiplying by (1, w_z) gives the measure including z."""
    if disjoint(cl):
        return np.prod(TOT[list(cl)], axis=0)
    return measure([cats_all[c] for c in cl], list(range(len(cl))))


def meas_tabs(ks):
    """Ordered measure allowing repeated classes (a repeated class requires distinct categories, hence
    distinct members)."""
    return measure([cats_all[c] for c in ks], list(range(len(ks))))


CATMEM = [None] * M.K                                    # class -> {category: one member}


def match_rep(cl, forbid=()):
    """Class tuple -> representatives with pairwise distinct categories (bipartite matching class ->
    category by augmenting paths, exact); None when there is none. forbid: excluded categories."""
    for c in cl:
        if CATMEM[c] is None:
            d = {}
            for x in M.members[c]:
                d.setdefault(int(fc.cat[x]), int(x))
            CATMEM[c] = d
    owner = {}

    def aug(i, seen):
        for cat in CATMEM[cl[i]]:
            if cat in forbid or cat in seen:
                continue
            seen.add(cat)
            if cat not in owner or aug(owner[cat], seen):
                owner[cat] = i
                return True
        return False
    for i in range(len(cl)):
        if not aug(i, set()):
            return None
    rep_ = [None] * len(cl)
    for cat, i in owner.items():
        rep_[i] = CATMEM[cl[i]][cat]
    return rep_


def reps_exact(cand, forbid=()):
    """After M.reps (first member + find_rep fallback), recover the remaining rows by exact matching."""
    R, valid = M.reps(cand)
    nfix = 0
    for t in np.nonzero(~valid)[0]:
        r_ = match_rep([int(x) for x in cand[t]], forbid)
        if r_ is not None:
            R[t] = r_
            valid[t] = True
            nfix += 1
    return R, valid, nfix


# ---------------------------------------------------------------------------------------------- weights 2 and 3 (class layer)
def w2_hits(cz, zi):
    tgt = Gs ^ M.G[cz]
    lo = np.searchsorted(Gsort, tgt, "left")
    hi = np.searchsorted(Gsort, tgt, "right")
    A_, B_ = [], []
    for t in np.nonzero(hi > lo)[0]:
        bb = nh[pos_sorted[lo[t]:hi[t]]]
        bb = bb[bb > nh[t]]
        if len(bb):
            A_.append(np.full(len(bb), nh[t]))
            B_.append(bb)
    hits = {}
    if A_:
        tri = np.stack([np.full(sum(map(len, A_)), cz), np.concatenate(A_), np.concatenate(B_)], 1)
        G, y, C = M.set_sig(tri)
        cand = tri[M.passes(G, y, C)]
        if len(cand):
            Rr, valid, _ = reps_exact(cand[:, 1:], forbid={int(fc.cat[zi])})
            rows = np.concatenate([np.full((len(cand), 1), zi), Rr], 1)[valid]
            cv = cand[valid]
            _, err = fc.evaluate(rows)
            for t in np.nonzero(err > 0)[0]:
                hits[tuple(sorted(int(x) for x in cv[t][1:]))] = (float(err[t]), [int(x) for x in rows[t]])
    return hits


def w3_hits(cz, zi):
    gz = M.G[cz]
    m = len(nh)
    surv, outs = [], []
    nbuf = 0

    def flush():
        nonlocal outs, nbuf
        if outs:
            t_ = np.concatenate(outs)
            q_ = np.concatenate([np.full((len(t_), 1), cz), t_], 1)
            G_, y_, C_ = M.set_sig(q_)
            surv.append(q_[M.passes(G_, y_, C_)])
        outs, nbuf = [], 0

    for ia in range(m - 2):
        tb = gz ^ Gs[ia] ^ Gs[ia + 1:]
        lo = np.searchsorted(Gsort, tb, "left")
        hi = np.searchsorted(Gsort, tb, "right")
        cnt = hi - lo
        sel = np.nonzero(cnt)[0]
        if not len(sel):
            continue
        c_ = cnt[sel]
        ibs = np.repeat(ia + 1 + sel, c_)
        off = np.repeat(lo[sel] - np.concatenate([[0], np.cumsum(c_)[:-1]]), c_)
        cs = pos_sorted[np.arange(int(c_.sum())) + off]
        k_ = cs > ibs
        if k_.any():
            outs.append(np.stack([np.full(int(k_.sum()), nh[ia]), nh[ibs[k_]], nh[cs[k_]]], 1))
            nbuf += int(k_.sum())
        if nbuf > 2_000_000:
            flush()
    flush()
    cand = np.concatenate(surv) if surv else np.zeros((0, 4), np.int64)
    hits = {}
    if len(cand):
        R3, valid, _ = reps_exact(cand[:, 1:], forbid={int(fc.cat[zi])})
        rows = np.concatenate([np.full((len(cand), 1), zi), R3], 1)[valid]
        cv = cand[valid]
        _, err = fc.evaluate(rows)
        for t in np.nonzero(err > 0)[0]:
            hits[tuple(sorted(int(x) for x in cv[t][1:]))] = (float(err[t]), [int(x) for x in rows[t]])
    return hits


# ---------------------------------------------------------------------------------------------- type A enumeration
def enum_A(cz, zi, sink):
    """Canonical split a<b<c<d (nh local order), (a,b)|(c,d): G_a^G_b^G_z = G_c^G_d (w4x.enum_quads
    with the target G_z)."""
    return enum_quads(M, nh, len(nh) - 3, a.buckets, a.chunk, sink, lambda s: log(f"  {s}"), target=M.G[cz])


def ring_A(r, keep_hits):
    zi, cz = zidx[r], zcls[r]
    st = dict(n_filter_survivors=0, n_valid=0, n_invalid_cat=0, n_accepting=0, n_mal_sets=0, n_mal=0, Mw=0.0)
    hits_all = {} if keep_hits else None
    top = []
    buf = []
    nbuf = [0]
    vr = np.random.default_rng(1000 + r)
    ver = dict(n=0, mismatch=0)

    def evaluate(cand):
        R, valid, nfix = reps_exact(cand, forbid={int(fc.cat[zi])})
        st["n_valid"] += int(valid.sum())
        st["n_invalid_cat"] += int((~valid).sum())
        st["n_rep_fixed_by_matching"] = st.get("n_rep_fixed_by_matching", 0) + nfix
        for t in np.nonzero(~valid)[0]:            # no matching => no category-distinct combination; re-checked exactly with measure
            assert meas([int(x) for x in cand[t]])[0] < 0.5, "a candidate without representatives has category-distinct combinations"
        rows = np.concatenate([np.full((int(valid.sum()), 1), zi), R[valid]], 1)
        cv = cand[valid]
        if not len(rows):
            return
        acc, err = fc.evaluate(rows)
        st["n_accepting"] += int((acc > 0).sum())
        for t in np.nonzero(err > 0)[0]:
            cl = tuple(sorted(int(x) for x in cv[t]))
            N = meas(cl)
            e = float(err[t])
            st["n_mal_sets"] += 1
            st["n_mal"] += int(round(N[0]))
            st["Mw"] += N[1] * e
            if keep_hits:
                hits_all[cl] = (e, [int(x) for x in rows[t]])
            if len(top) < 200 or vr.random() < 0.001:
                top.append(dict(classes=list(cl), err=e, n=int(round(N[0])), Mw=float(N[1] * e),
                                example=[mf._desc(fc, int(x)) for x in rows[t]], idx=[int(x) for x in rows[t]]))
            if ver["n"] < 20000 and (st["n_mal_sets"] <= 500 or vr.random() < 0.01):
                rr = []
                for _ in range(a.verify_members):
                    pick = [zi] + [int(vr.choice(M.members[c])) for c in cl]
                    if len({int(fc.cat[x]) for x in pick}) == 5:
                        rr.append(pick)
                if rr:
                    _, y_ = fc.evaluate(np.array(rr, np.int64))
                    ver["n"] += len(rr)
                    ver["mismatch"] += int((y_ != e).sum())

    def sink(quads):
        q5 = np.concatenate([np.full((len(quads), 1), cz), quads], 1)
        G, y, C = M.set_sig(q5)
        ok = M.passes(G, y, C)
        if ok.any():
            buf.append(quads[ok])
            nbuf[0] += int(ok.sum())
            st["n_filter_survivors"] += int(ok.sum())
            if nbuf[0] >= a.eval_batch:
                evaluate(np.concatenate(buf))
                buf.clear()
                nbuf[0] = 0

    t0 = time.time()
    n_coll = enum_A(cz, zi, sink)
    if buf:
        evaluate(np.concatenate(buf))
    st.update(n_G_collisions=n_coll, member_verify=ver, seconds=time.time() - t0,
              top_hits=sorted(top, key=lambda h: -h["Mw"])[:60])
    return st, hits_all


# ---------------------------------------------------------------------------------------------- types B and C
def ring_BC(h2, h3):
    B = dict(n=0, Mw=0.0)
    for cl, (e, _) in h3.items():
        for hc in harm:
            N = meas([hc] + list(cl))
            B["n"] += int(round(N[0]))
            B["Mw"] += N[1] * e
    C1 = dict(n=0, Mw=0.0)
    C2 = dict(n=0, Mw=0.0, n_overlap_classes=0)
    C3 = dict(n=0, Mw=0.0)
    for (b, c), (e, _) in h2.items():
        # C1: two harmless members (same harmless class: ordered / 2; different harmless classes: product)
        for i, hc in enumerate(harm):
            N = meas_tabs([hc, hc, b, c]) / 2
            C1["n"] += N[0]
            C1["Mw"] += N[1] * e
            for hc2 in harm[i + 1:]:
                N = meas([hc, hc2, b, c])
                C1["n"] += N[0]
                C1["Mw"] += N[1] * e
        # C2: two members of a class x (x in nh, x not in {b, c})
        ov = set()
        for cat in KEYS[b] | KEYS[c]:
            ov |= cat2cls[cat]
        ov = {x for x in ov if nh_mask[x] and x not in (b, c)}
        C2["n_overlap_classes"] += len(ov)
        base = meas([b, c])
        sp = SP2_nh - P2[b] - P2[c] - (P2[sorted(ov)].sum(0) if ov else 0)
        N = sp * base / 2
        for x in ov:
            N = N + meas_tabs([x, x, b, c]) / 2
        C2["n"] += N[0]
        C2["Mw"] += N[1] * e
        # C3: three members of class b plus c, or three members of class c plus b
        for u, v in ((b, c), (c, b)):
            if not (KEYS[u] & KEYS[v]):
                N = P3[u] * TOT[v] / 6
            else:
                N = meas_tabs([u, u, u, v]) / 6
            C3["n"] += N[0]
            C3["Mw"] += N[1] * e
    for d in (C1, C2, C3):
        d["n"] = float(d["n"])
    return B, C1, C2, C3


# ---------------------------------------------------------------------------------------------- gate
def gate(r, h2, h3, hA):
    zi, cz = zidx[r], zcls[r]
    rng = np.random.default_rng(a.gate_seed + r)
    S = set()
    ex = dict(A=0, B=0, C2=0, C3=0)

    def pick(dct, k):
        keys = list(dct)
        return [keys[i] for i in rng.permutation(len(keys))[:k]]
    for cl in pick(hA, a.gate_nA):
        S.update(hA[cl][1][1:])
        ex["A"] += 1
    for cl in pick(h3, a.gate_nB):
        S.update(h3[cl][1][1:])
        ex["B"] += 1
    used = set()
    for cl in pick(h2, a.gate_nC):
        idx = h2[cl][1][1:]
        S.update(idx)
        used |= {int(fc.cat[x]) for x in idx}
        b = cl[0]
        mem = [x for x in M.members[b] if int(fc.cat[x]) not in used]
        if len(mem) >= 2:                          # C3: two more members of class b
            p_ = rng.choice(mem, 2, replace=False)
            if fc.cat[p_[0]] != fc.cat[p_[1]]:
                S.update(int(x) for x in p_)
                ex["C3"] += 1
        for _ in range(50):                        # C2: two members of one random class x
            x = int(rng.choice(nh))
            mem = [y for y in M.members[x] if int(fc.cat[y]) not in used]
            if x not in cl and len(mem) >= 2:
                p_ = rng.choice(mem, 2, replace=False)
                if fc.cat[p_[0]] != fc.cat[p_[1]]:
                    S.update(int(y) for y in p_)
                    ex["C2"] += 1
                    break
    hm = [x for hc in harm for x in M.members[hc]]
    S.update(int(x) for x in rng.choice(hm, min(len(hm), a.gate_harmless), replace=False))
    S.update(int(x) for x in rng.choice(others, a.gate_random, replace=False))
    S.discard(zi)
    S = np.array(sorted(S), np.int64)
    cS = fc.cat[S]
    kS = M.lcls[S]
    GS = M.G[kS]
    gz = M.G[cz]
    t0 = time.time()
    ne = npos = npred = nmis = nok = 0
    bytype = defaultdict(lambda: [0, 0])
    mis_ex = []

    def predict(ks):
        red = []
        for k in ks:
            if k in harm_set:
                continue
            if k in red:
                red.remove(k)
            else:
                red.append(k)
        key = tuple(sorted(red))
        if len(key) == 4:
            return "A", hA.get(key, (0.0,))[0]
        if len(key) == 3:
            return "B", h3.get(key, (0.0,))[0]
        if len(key) == 2:
            nharm = sum(k in harm_set for k in ks)
            return ("C1" if nharm == 2 else "C23"), h2.get(key, (0.0,))[0]
        return "R<=1", 0.0
    m = len(S)
    for i in range(m - 3):
        for j in range(i + 1, m - 2):
            if cS[j] == cS[i]:
                continue
            for k in range(j + 1, m - 1):
                if cS[k] == cS[i] or cS[k] == cS[j]:
                    continue
                ll = np.arange(k + 1, m)
                ll = ll[(cS[ll] != cS[i]) & (cS[ll] != cS[j]) & (cS[ll] != cS[k])]
                if not len(ll):
                    continue
                rows = np.stack([np.full(len(ll), zi), np.full(len(ll), S[i]), np.full(len(ll), S[j]),
                                 np.full(len(ll), S[k]), S[ll]], 1)
                _, ee = fc.evaluate(rows)
                ne += len(ll)
                gsum = GS[i] ^ GS[j] ^ GS[k] ^ GS[ll]
                cand = np.nonzero((gsum == gz) | (ee > 0))[0]
                for t in cand:
                    ks = [int(kS[i]), int(kS[j]), int(kS[k]), int(kS[ll[t]])]
                    typ, pe = predict(ks)
                    e = float(ee[t])
                    if pe > 0:
                        npred += 1
                    if e > 0:
                        npos += 1
                        bytype[typ][0] += 1
                    if abs(pe - e) > 1e-12:
                        nmis += 1
                        if len(mis_ex) < 10:
                            mis_ex.append(dict(idx=[int(x) for x in rows[t]], classes=ks, brute=e, pred=pe, type=typ))
                    elif e > 0:
                        nok += 1
                        bytype[typ][1] += 1
    return dict(ring=r, n_subset=int(m), seeded=ex, n_evaluated=ne, n_brute_pos=npos, n_pred_pos=npred,
                n_mismatch=nmis, n_match_pos=nok, brute_pos_by_type={k: dict(n=v[0], match=v[1]) for k, v in bytype.items()},
                mismatch_examples=mis_ex, seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------------- main loop
rings = [int(x) for x in a.rings.split(",")]
for r in rings:
    pf = parts / f"ring{r}.json"
    if pf.exists():
        log(f"ring {r}: {pf} exists, skipped")
        continue
    t_r = time.time()
    zi, cz = zidx[r], zcls[r]
    a0, e0 = fc.evaluate([[zi]])
    assert a0[0] == 0.0, "z alone must be rejected"
    _, e1 = fc.evaluate(np.stack([np.full(len(others), zi), others], 1))
    assert not (e1 > 0).any(), "Zbar x weight 1 malignant is nonzero: |R| = 1 is no longer 0"
    h2 = w2_hits(cz, zi)
    M2 = sum(meas(list(cl))[1] * e for cl, (e, _) in h2.items())
    h3 = w3_hits(cz, zi)
    M3 = sum(meas(list(cl))[1] * e for cl, (e, _) in h3.items())
    M3h = sum(meas([hc] + list(cl))[1] * e for cl, (e, _) in h2.items() for hc in harm)
    ref = REF["per_ring"][str(r)]
    chk = dict(M2=pn_prime * M2, M2_ref=ref["w2"]["M_cond"], M3=pn_prime * M3, M3_ref=ref["w3"]["M_cond"],
               M3h=pn_prime * M3h, M3h_ref=ref["w3"]["harmless_combo"]["M_cond"],
               n_w2=len(h2), n_w2_ref=ref["w2"]["n_malignant_class_triples"], n_w3=len(h3), n_w3_ref=ref["w3"]["n_malignant_class_quads"])
    for x in ("M2", "M3", "M3h"):
        assert abs(chk[x] - chk[x + "_ref"]) <= 1e-9 * max(abs(chk[x + "_ref"]), 1e-300), (x, chk)
    log(f"ring {r}: w2 {len(h2)} w3 {len(h3)} agree with zbar123b {chk}")
    stA, hA = ring_A(r, keep_hits=(r == a.gate_ring))
    log(f"ring {r}: A {({k: v for k, v in stA.items() if k != 'top_hits'})}")
    B, C1, C2, C3 = ring_BC(h2, h3)
    Mcond = dict(A=pn_prime * stA["Mw"], B=pn_prime * B["Mw"], C1=pn_prime * C1["Mw"], C2=pn_prime * C2["Mw"], C3=pn_prime * C3["Mw"])
    g = gate(r, h2, h3, hA) if r == a.gate_ring else None
    if g:
        log(f"ring {r}: gate {g}")
    rec = dict(ring=r, z=dict(acc=float(a0[0]), err=float(e0[0])), check_w23=chk,
               A={k: v for k, v in stA.items()}, B=B, C1=C1, C2=C2, C3=C3, M_cond=Mcond,
               M4_cond=sum(Mcond.values()), contrib=wz * sum(Mcond.values()), gate=g,
               seconds=time.time() - t_r, peak_rss_MB=peak_mb(),
               script_md5=md5(__file__))
    pf.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
    log(f"ring {r}: M4_cond {rec['M4_cond']:.4e} by type {Mcond} [{rec['seconds']:.0f}s] -> {pf}")
    del hA

done = sorted(int(p.stem[4:]) for p in parts.glob("ring*.json"))
if done == list(range(10)):
    recs = [jl(parts / f"ring{r}.json") for r in range(10)]
    contrib = sum(x["contrib"] for x in recs)
    by = {t: sum(wz * x["M_cond"][t] for x in recs) / A0 for t in ("A", "B", "C1", "C2", "C3")}
    lower = {k: REF["total"]["delta_by_weight"][k] for k in ("w1", "w2", "w3")}
    res = dict(task="dZbar weight 4: Zbar input x 4 circuit faults (accepted and wrong)", tag=a.tag,
               script=Path(__file__).name, script_md5=md5(__file__),
               libs=dict(w4lib=md5(HERE / "w4lib.py"), w4x=md5(HERE / "w4x.py"), zbar123b=md5(HERE / "zbar123b.py")),
               p=1e-3, noise="uniform", p_init=P_INIT, w_z=wz, A0=A0, p_none_prime=pn_prime,
               input=dict(magna=a.magna, magna_md5=md5(a.magna), meta=a.meta, w2=a.w2, ref=a.ref, ref_md5=md5(a.ref)),
               model=M.stats, per_ring={str(x["ring"]): x for x in recs},
               total=dict(contrib4=contrib, delta4=contrib / A0, delta4_by_type=by, delta_w1_w3_ref=lower,
                          delta_w1_w4=sum(lower.values()) + contrib / A0),
               gate=[x["gate"] for x in recs if x["gate"]],
               seconds_this_process=time.time() - T00,
               peak_rss_MB_this_process=peak_mb())
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    log(json.dumps(res["total"], ensure_ascii=False))
else:
    log(f"rings done {done}; not all 10 rings present, {out} not written")
