# Exact weight-3 evaluation over linear-signature equivalence classes: hash-join enumeration of
# candidate class triples from the T-branch linear model's necessary condition, every candidate
# handed to magna for the exact accept-and-wrong verdict. Driven as a subprocess by
# catm3z_verify.py.
"""(Same logic as the weight-3 exact checker, with two changes -- hits are all saved, not truncated
to the first 300, and carry the member indices idx; w3lin is imported from the same directory.)
Exact weight-3 evaluation: the T-branch linear model gives "malignant => necessary condition";
hash joins enumerate the class triples satisfying the necessary condition, then all of them go to
magna (magna_fast batch entry) for the exact "accepted and wrong". Triples excluded by the
necessary condition have accept-and-wrong exactly 0; no sampling.

Equivalence classes: grouped by linear signature (postselected detector flips, observable flips,
contacts) (coarser than FrameKeys keys; two faults with equal signature differ by a contact-free,
flip-free Pauli, inert in any combination). When weight-1 malignancy is 0, triples with a repeated
class {a,a,b} == {b} are not malignant, and triples containing a harmless class (all-zero
signature) reduce to a pair, not malignant when weight-2 malignancy is 0 -- both are skipped
(premises checked from the w1/w2 results, see --w2x).
Enumeration of distinct classes a<b<c in four stages (C1 = classes whose closure contacts contain
a "z_pos detector part nonzero" position, C0 = the rest):
  I   C0xC0xC0: no tunable branch => the condition is exactly s_a XOR s_b XOR s_c detector part
      = 0; then require observable != 0 or a readout contact.
  II  C1xC0xC0: the relevant contacts of c_F are those of a => the condition is exactly
      s_F in W_a (the contact span of a); quotient by W_a per a, then a two-sum join.
  III C1xC1xC0, IV C1xC1xC1: necessary-condition joins on quotients by the global W (the span of
      all relevant z_pos).
The hash is a GF(2)-linear 64-bit random hash: it can only add candidates (collisions), never miss
one.

    python -I w3x_all.py [--variant <dir>] --magna X.base.magna --nobs 10 \
        --w2x out/w2x.json --A0 <hunt A0> --workers 4 --out out/w3x.json [--stats-only]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for w3lin (same-directory copy)
import os  # noqa: E402
_MA = Path(__file__).resolve().parents[3] / "magna_accel"  # magna_accel/ (this file lives in switching/checks/catm3z/)
sys.path.insert(0, str(_MA))
import magna_fast as mf  # noqa: E402
assert Path(mf.__file__).resolve().parent == _MA, f"magna_fast must come from {_MA}, got {mf.__file__}"
from w3lin import Echelon, LinearModel, lin_hash, reduce_rows  # noqa: E402

_G: dict = {}


def find_rep3(fc, members, a, b, c):
    for i in members[a]:
        for j in members[b]:
            if fc.cat[j] == fc.cat[i]:
                continue
            for k in members[c]:
                if fc.cat[k] != fc.cat[i] and fc.cat[k] != fc.cat[j]:
                    return i, j, k
    return None


def _eval_chunk(args):
    tri = args
    fc = _G["fc"]
    acc, err = fc.evaluate(tri)
    return acc, err


def triple_measure(cats, a, b, c):
    """Sum over i in a, j in b, k in c with the three noise categories pairwise distinct of
    v_i v_j v_k (a, b, c distinct); v an (m,) vector; cats[x] = {cat: v}."""
    da, db, dc = cats[a], cats[b], cats[c]
    Va, Vb, Vc = sum(da.values()), sum(db.values()), sum(dc.values())
    Oab = sum((da[t] * db[t] for t in da.keys() & db.keys()), np.zeros_like(Va))
    Oac = sum((da[t] * dc[t] for t in da.keys() & dc.keys()), np.zeros_like(Va))
    Obc = sum((db[t] * dc[t] for t in db.keys() & dc.keys()), np.zeros_like(Va))
    Tabc = sum((da[t] * db[t] * dc[t] for t in da.keys() & db.keys() & dc.keys()), np.zeros_like(Va))
    return Va * Vb * Vc - Oab * Vc - Oac * Vb - Obc * Va + 2 * Tabc


def join_pairs_sum(Hrows, Hset, target, rows_idx, set_idx, need_gt):
    """For each j in rows, find k in set with Hrows[j] ^ Hset[k] == target (target scalar or as
    long as rows). Returns (j, k) index pairs (in rows_idx / set_idx space); need_gt keeps only
    set_idx[k] > rows_idx[j]."""
    order = np.argsort(Hset, kind="stable")
    Hs = Hset[order]
    t = Hrows ^ target
    lo = np.searchsorted(Hs, t, "left")
    hi = np.searchsorted(Hs, t, "right")
    cnt = hi - lo
    tot = int(cnt.sum())
    if tot == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    J = np.repeat(np.arange(len(t)), cnt)
    off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    Kk = order[np.repeat(lo, cnt) + off]
    jj, kk = rows_idx[J], set_idx[Kk]
    if need_gt:
        m = kk > jj
        jj, kk = jj[m], kk[m]
    return jj, kk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=os.environ.get("MAGNA_ACCEL_VARIANT"),
                    help="separately built variant directory (build_native.sh output); default = env "
                         "MAGNA_ACCEL_VARIANT, else the installed magna wheel")
    ap.add_argument("--magna", required=True)
    ap.add_argument("--nobs", type=int, required=True)
    ap.add_argument("--w2x", default=None, help="result of w2_drv.py (checks the weight-1 / weight-2 malignancy-0 premise)")
    ap.add_argument("--A0", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--max-cand", type=float, default=3e8)
    ap.add_argument("--verify-members", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mf.use_variant(a.variant)
    T0 = time.perf_counter()
    res: dict = dict(magna=a.magna)
    fc = mf.FastCircuit(a.magna, nobs=a.nobs)
    fk = mf.FrameKeys(fc)
    LM = LinearModel(fc, fk)
    n, P = LM.n, LM.P
    res.update(n_singles=n, n_positions=P, n_tlines=len(LM.tlines), z_has_contacts=LM.z_has_contacts,
               n_det_relevant_pos=int(LM.det_relevant.sum()), ndet_post=LM.ndet, nobs=LM.nobs,
               t_setup=time.perf_counter() - T0)
    print("setup", json.dumps(res), flush=True)
    # linear signatures consistent within FrameKeys classes (model self-check)
    cls_fk, members_fk, _ = mf.classes(fk)
    rep_fk = np.array([m[0] for m in members_fk])
    sig = np.concatenate([LM.det[:n], LM.obs[:n, None], LM.ct[:n]], 1)
    res["fk_class_linear_consistent"] = bool((sig == sig[rep_fk[cls_fk]]).all())
    # linear classes
    u, lcls = np.unique(sig, axis=0, return_inverse=True)
    lcls = lcls.ravel()
    K = len(u)
    members = [[] for _ in range(K)]
    for i, c in enumerate(lcls):
        members[c].append(i)
    harmless = [k for k in range(K) if not u[k].any()]
    nwd = LM.det.shape[1]
    Dc = u[:, :nwd]
    Oc = u[:, nwd]
    Cc = u[:, nwd + 1:]
    cint = [int.from_bytes(np.ascontiguousarray(Cc[k]).tobytes(), "little") for k in range(K)]
    clos = [LM.closure(m) for m in cint]
    rel = LM.relmask
    C1 = np.array([k for k in range(K) if (clos[k] & rel) and k not in harmless], np.int64)
    C0 = np.array([k for k in range(K) if not (clos[k] & rel) and k not in harmless], np.int64)
    ro_pos = sum(1 << k for k in range(P) if LM.zobs[k] != 0 and not LM.det_relevant[k])
    res.update(n_linear_classes=K, n_fk_classes=len(members_fk), n_harmless_classes=len(harmless),
               n_harmless_members=int(sum(len(members[k]) for k in harmless)), n_C0=len(C0), n_C1=len(C1))
    # premise check
    if a.w2x:
        w2 = json.loads(Path(a.w2x).read_text())
        res["premise"] = dict(w1_n_malignant=w2["w1_n_malignant"], w2_n_malignant=w2["w2_n_malignant"])
        if w2["w1_n_malignant"] or w2["w2_n_malignant"]:
            res["premise_warning"] = ("weight-1/weight-2 malignant nonzero: skipped {a,a,b} "
                                      "and triples containing a harmless class are no longer 0; "
                                      "this result covers only triples with distinct "
                                      "non-harmless classes")
    rng = np.random.default_rng(a.seed)
    R = rng.integers(0, 2 ** 63, LM.ndet, dtype=np.int64).astype(np.uint64) | (rng.integers(0, 2, LM.ndet).astype(np.uint64) << np.uint64(63))
    hD = lin_hash(Dc, R)
    zrows = LM.zdet
    hz = lin_hash(zrows, R)
    cand = []
    stats = {}
    # ---- I: C0^3, detectors exactly 0
    t0 = time.perf_counter()
    H0 = hD[C0]
    nI = 0
    for ii in range(len(C0) - 2):
        jj, kk = join_pairs_sum(H0[ii + 1:], H0, H0[ii], np.arange(ii + 1, len(C0)), np.arange(len(C0)), True)
        if len(jj):
            A_, B_, C_ = C0[np.full(len(jj), ii)], C0[jj], C0[kk]
            # observable != 0, or a readout contact
            ob = Oc[A_] ^ Oc[B_] ^ Oc[C_]
            keep = ob != 0
            if ro_pos and (~keep).any():
                for t in np.nonzero(~keep)[0]:
                    if LM.closure(cint[A_[t]] ^ cint[B_[t]] ^ cint[C_[t]]) & ro_pos:
                        keep[t] = True
            nI += len(jj)
            if keep.any():
                cand.append(np.stack([A_[keep], B_[keep], C_[keep]], 1))
    stats["I"] = dict(n_det_zero=nI, n_cand=int(sum(len(x) for x in cand)), seconds=time.perf_counter() - t0)
    print("I", stats["I"], flush=True)
    # ---- II: a in C1, b < c in C0, quotient by W_a
    t0 = time.perf_counter()
    nII = 0
    D0 = Dc[C0]
    cache = {}
    for a_ in C1:
        key = clos[a_] & rel
        if key not in cache:
            ech = Echelon()
            m, k = key, 0
            while m:
                if m & 1:
                    ech.add(LM._row_int(zrows[k]))
                m >>= 1
                k += 1
            pk = ech.packed(nwd)
            hb = lin_hash(pk[2], R) if len(pk[0]) else np.zeros(0, np.uint64)
            _, H0r = reduce_rows(D0, H0, pk, hb)
            ra = ech.reduce(LM._row_int(Dc[a_]))
            ta = lin_hash(np.frombuffer(ra.to_bytes(nwd * 8, "little"), np.uint64)[None, :], R)[0]
            if len(cache) < 256:
                cache[key] = (H0r, pk, hb, ech)
        else:
            H0r, pk, hb, ech = cache[key]
            ra = ech.reduce(LM._row_int(Dc[a_]))
            ta = lin_hash(np.frombuffer(ra.to_bytes(nwd * 8, "little"), np.uint64)[None, :], R)[0]
        jj, kk = join_pairs_sum(H0r, H0r, ta, np.arange(len(C0)), np.arange(len(C0)), True)
        if len(jj):
            nII += len(jj)
            cand.append(np.stack([np.full(len(jj), a_), C0[jj], C0[kk]], 1))
        if nII > a.max_cand:
            break
    stats["II"] = dict(n_cand=nII, n_W_cache=len(cache), seconds=time.perf_counter() - t0)
    print("II", stats["II"], flush=True)
    # ---- III, IV: global quotient
    t0 = time.perf_counter()
    eg = Echelon()
    for k in range(P):
        if LM.det_relevant[k]:
            eg.add(LM._row_int(zrows[k]))
    pkg = eg.packed(nwd)
    hbg = lin_hash(pkg[2], R) if len(pkg[0]) else np.zeros(0, np.uint64)
    _, G = reduce_rows(Dc, hD, pkg, hbg)
    res["dim_W_global"] = len(pkg[0])
    G1, G0 = G[C1], G[C0]
    nIII = nIV = 0
    for ii in range(len(C1)):
        if ii + 1 < len(C1):
            jj, kk = join_pairs_sum(G1[ii + 1:], G0, G1[ii], np.arange(ii + 1, len(C1)), np.arange(len(C0)), False)
            if len(jj):
                nIII += len(jj)
                cand.append(np.stack([np.full(len(jj), C1[ii]), C1[jj], C0[kk]], 1))
            jj, kk = join_pairs_sum(G1[ii + 1:], G1, G1[ii], np.arange(ii + 1, len(C1)), np.arange(len(C1)), True)
            if len(jj):
                nIV += len(jj)
                cand.append(np.stack([np.full(len(jj), C1[ii]), C1[jj], C1[kk]], 1))
        if nIII + nIV > a.max_cand:
            break
    stats["III"] = dict(n_cand=nIII)
    stats["IV"] = dict(n_cand=nIV, seconds_III_IV=time.perf_counter() - t0)
    print("III/IV", stats["III"], stats["IV"], flush=True)
    res["stages"] = stats
    cand = np.concatenate(cand) if cand else np.zeros((0, 3), np.int64)
    res["n_candidates"] = int(len(cand))
    res["max_cand_hit"] = bool(nII > a.max_cand or nIII + nIV > a.max_cand)
    res["t_enumerate"] = time.perf_counter() - T0
    if a.stats_only:
        res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, default=str))
        return
    # ---- exact magna verdict on every candidate
    t0 = time.perf_counter()
    rep = np.array([m[0] for m in members], np.int64)
    ra_, rb_, rc_ = rep[cand[:, 0]], rep[cand[:, 1]], rep[cand[:, 2]]
    bad = (fc.cat[ra_] == fc.cat[rb_]) | (fc.cat[rb_] == fc.cat[rc_]) | (fc.cat[ra_] == fc.cat[rc_])
    valid = np.ones(len(cand), bool)
    for t in np.nonzero(bad)[0]:
        r = find_rep3(fc, members, *cand[t])
        if r is None:
            valid[t] = False
        else:
            ra_[t], rb_[t], rc_[t] = r
    tri = np.stack([ra_, rb_, rc_], 1)[valid]
    cv = cand[valid]
    if a.workers > 1 and len(tri) > 200000:
        import multiprocessing as mp
        path, task = fc.path, fc.comp.task["raw"]

        def init():
            _G["fc"] = mf.FastCircuit(path, task=task)
        chunks = np.array_split(tri, max(1, len(tri) // 200000))
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(a.workers, initializer=init) as pool:
            outs = pool.map(_eval_chunk, chunks, chunksize=1)
        acc = np.concatenate([o[0] for o in outs])
        err = np.concatenate([o[1] for o in outs])
    else:
        acc, err = fc.evaluate(tri)
    t_eval = time.perf_counter() - t0
    w = fc.prob / (1 - fc.pcat[fc.cat])
    cats = []
    for k in range(K):
        d = {}
        for i in members[k]:
            d[int(fc.cat[i])] = d.get(int(fc.cat[i]), np.zeros(2)) + np.array([1.0, w[i]])
        cats.append(d)
    mal = np.nonzero(err > 0)[0]
    n_mal = 0
    mass = 0.0
    hits = []
    for t in mal:
        N = triple_measure(cats, *cv[t])
        n_mal += int(round(N[0]))
        mass += N[1] * err[t]
        hits.append(dict(classes=cv[t].tolist(), acceptance=float(acc[t]), accept_and_wrong=float(err[t]),
                         n_triples=int(round(N[0])), mass=float(N[1] * err[t] * fc.p_none),
                         example=[mf._desc(fc, int(x)) for x in tri[t]], idx=[int(x) for x in tri[t]]))
    # member-substitution check: every malignant class triple + 2000 random candidates, re-judged
    # with --verify-members substituted members each
    vrng = np.random.default_rng(a.seed + 1)
    vi = list(mal) + list(vrng.choice(len(tri), min(2000, len(tri)), replace=False)) if len(tri) else []
    nv = nbad = 0
    for t in vi:
        A_, B_, C_ = cv[t]
        rows = []
        for _ in range(a.verify_members):
            i = int(vrng.choice(members[A_]))
            j = int(vrng.choice(members[B_]))
            k = int(vrng.choice(members[C_]))
            if len({int(fc.cat[i]), int(fc.cat[j]), int(fc.cat[k])}) == 3:
                rows.append([i, j, k])
        if rows:
            x, y = fc.evaluate(np.array(rows, np.int64))
            nv += len(rows)
            nbad += int(((x != acc[t]) | (y != err[t])).sum())
    res.update(n_candidates_valid=int(valid.sum()), n_candidates_accepting=int((acc > 0).sum()),
               w3_n_malignant_class_triples=len(mal), w3_n_malignant=n_mal, w3_accept_wrong_mass=mass * fc.p_none,
               w3_delta_1mF=(mass * fc.p_none / a.A0 if a.A0 else None), A0=a.A0,
               member_verify=dict(n=nv, mismatch=nbad), t_eval=t_eval,
               hits=sorted(hits, key=lambda h: -h["mass"]),
               t_total=time.perf_counter() - T0, workers=a.workers,
               peak_rss_MB_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None,
               peak_rss_MB_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 if resource else None)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "hits"}, default=str))


if __name__ == "__main__":
    main()
