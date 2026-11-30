"""Exact weight-4 decision (the "accepted and wrong" mass E_4, delta_4 = E_4/A0, the number of
malignant quadruples), same conventions as the acceptance pipeline's weight-3 stage (the
generalization of checks/catm3z/w3x_all.py), built on this group's w4lib (which itself builds on
checks/catm3z/w3lin and magna_accel).

Quadruples are typed by their linear classes (the class definition and the filter live in
w4lib.py):
  (a) four pairwise distinct non-harmless classes: the main enumeration. Meet-in-the-middle:
      class pairs (a, b) are grouped by the hash G_a XOR G_b, and collisions G_ab = G_cd are
      collected (canonical split a < b < c < d, (a, b)|(c, d)); the collisions then go through
      w4lib's exact linear necessary condition, and every survivor is handed to magna's exact
      decision.
  (b) one harmless class + three pairwise distinct non-harmless classes == that triple: malignant
      <=> the triple is malignant (--w3x supplies the malignant weight-3 class triples); each
      harmless member is re-checked against magna.
  (c) quadruples with a repeated class {a, a, ...}: the difference of two members of one class is
      a touchless, flipless Pauli, == a combination of weight <= 2; with weight-1 / weight-2
      malignancy zero (checked against --w2x) these are zero. Two or more harmless classes
      likewise == weight <= 2.
--scope all: the full enumeration of (a). --scope touch --meta M: only quadruples containing at
least one class that touches the check segment (a class with at least one member belonging to the
check-segment-only single-fault convention; this covers every fault quadruple with >= 1 check-
segment fault); those classes are placed first in the local order, so the smallest a of the
canonical split is among them.
Hash collisions only add candidates, never miss any.

    python -I w4x.py --magna X.base.magna --nobs 10 --w2x w2.json [--w3x w3.json] --A0 <A0> \
        [--scope all|touch --meta meta.json] [--buckets 0] [--workers 4] [--count-only] --out out.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w4lib import Model, measure, mf  # noqa: E402

_G: dict = {}


def _eval_chunk(rows):
    return _G["fc"].evaluate(rows)


def evaluate(fc, rows, workers):
    if workers > 1 and len(rows) > 200000:
        import multiprocessing as mp
        if "fork" not in mp.get_all_start_methods():
            return fc.evaluate(rows)
        path, task = fc.path, fc.comp.task["raw"]

        def init():
            _G["fc"] = mf.FastCircuit(path, task=task)
        chunks = np.array_split(rows, max(1, len(rows) // 100000))
        with mp.get_context("fork").Pool(workers, initializer=init) as pool:
            outs = pool.map(_eval_chunk, chunks, chunksize=1)
        return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])
    return fc.evaluate(rows)


def enum_quads(M, loc, t, bucket_bits, chunk, sink, log, target=0):
    """loc: local order -> global class number; only a < t is enumerated. For every G-collision
    block calls sink(quads_global). Returns the total number of collisions.
    target: a nonzero hash g makes the collision condition G_a^G_b^g = G_c^G_d instead of
    G_ab = G_cd (zbar4.py uses it with g = G_z; the default 0 leaves the enumeration unchanged)."""
    Gl = M.G[loc]
    m = len(loc)
    nb = 1 << bucket_bits
    bmask = np.uint64(nb - 1)
    n_coll = 0
    for q in range(nb):
        t0 = time.perf_counter()
        H2, C2, D2 = [], [], []
        for c in range(m - 1):
            h = Gl[c] ^ Gl[c + 1:]
            sel = np.nonzero((h & bmask) == np.uint64(q))[0] if nb > 1 else np.arange(len(h))
            if len(sel):
                H2.append(h[sel])
                C2.append(np.full(len(sel), c, np.int32))
                D2.append((sel + c + 1).astype(np.int32))
        H2 = np.concatenate(H2)
        C2 = np.concatenate(C2)
        D2 = np.concatenate(D2)
        o = np.lexsort((C2, H2))
        H2, C2, D2 = H2[o], C2[o], D2[o]
        del o
        uh, start = np.unique(H2, return_index=True)
        n2 = len(H2)
        del H2
        cntg = np.diff(np.append(start, n2))
        key2 = np.repeat(np.arange(len(uh), dtype=np.int64), cntg) * m + C2
        del C2, cntg, start
        nq = 0
        for a in range(min(t, m - 1)):
            h1 = Gl[a] ^ Gl[a + 1:]
            if target:
                h1 = h1 ^ np.uint64(target)
            b = np.arange(a + 1, m)
            if nb > 1:
                s = (h1 & bmask) == np.uint64(q)
                h1, b = h1[s], b[s]
            if not len(h1):
                continue
            r = np.minimum(np.searchsorted(uh, h1), len(uh) - 1)
            ok = uh[r] == h1
            r, b = r[ok].astype(np.int64), b[ok]
            lo = np.searchsorted(key2, r * m + b, "right")
            hi = np.searchsorted(key2, (r + 1) * m, "left")
            cnt = hi - lo
            k = cnt > 0
            lo, cnt, b = lo[k], cnt[k], b[k]
            if not len(cnt):
                continue
            cs = np.cumsum(cnt)
            n_coll += int(cs[-1])
            nq += int(cs[-1])
            s0 = 0
            while s0 < len(cnt):
                base = cs[s0 - 1] if s0 else 0
                e0 = max(int(np.searchsorted(cs, base + chunk, "right")), s0 + 1)
                sl, sc, sb = lo[s0:e0], cnt[s0:e0], b[s0:e0]
                tot = int(sc.sum())
                J = np.repeat(np.arange(len(sc)), sc)
                off = np.arange(tot) - np.repeat(np.cumsum(sc) - sc, sc)
                K2 = np.repeat(sl, sc) + off
                quad = np.stack([np.full(tot, a), sb[J], key2[K2] % m, D2[K2]], 1)
                sink(loc[quad])
                s0 = e0
        log(f"bucket {q}/{nb}: pairs2 {n2} distinct {len(uh)} collisions {nq} ({time.perf_counter() - t0:.1f}s)")
        del key2, D2, uh
    return n_coll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--magna", required=True)
    ap.add_argument("--nobs", type=int, required=True)
    ap.add_argument("--w2x", required=True, help="weight-1/2 result (the premise that type (c) is zero)")
    ap.add_argument("--w3x", default=None, help="weight-3 result (type (b): harmless class + malignant triple)")
    ap.add_argument("--A0", type=float, required=True)
    ap.add_argument("--scope", choices=("all", "touch"), default="all")
    ap.add_argument("--meta", default=None, help="with --scope touch: the circuit meta.json (step_labels, tick_offset, roles)")
    ap.add_argument("--buckets", type=int, default=0, help="hash bucket bits (memory saving; 0 = no bucketing)")
    ap.add_argument("--chunk", type=int, default=4_000_000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--count-only", action="store_true", help="only count G collisions and filter survivors, no magna")
    ap.add_argument("--check-invalid", action="store_true",
                    help="only re-check the candidates with no category-distinct representative: count member "
                         "combinations with pairwise distinct categories exactly per candidate; all must be 0 "
                         "(no magna)")
    ap.add_argument("--max-surv", type=float, default=5e7)
    ap.add_argument("--verify-members", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} already exists, refusing to overwrite"
    T0 = time.perf_counter()

    def log(s):
        print(f"[{time.perf_counter() - T0:7.1f}s] {s}", flush=True)

    res: dict = dict(script=str(Path(__file__).resolve()), args=vars(a), p=1e-3)
    M = Model(a.magna, a.nobs, seed=a.seed)
    fc = M.fc
    res["model"] = M.stats
    log(f"model {M.stats}")
    w2 = json.loads(Path(a.w2x).read_text())
    res["premise"] = dict(w1_n_malignant=w2["w1_n_malignant"], w2_n_malignant=w2["w2_n_malignant"])
    assert w2["w1_n_malignant"] == 0 and w2["w2_n_malignant"] == 0, \
        "weight-1/2 malignancy nonzero: type (c) is no longer zero, this script does not apply"
    nh = np.array([k for k in range(M.K) if k not in set(M.harmless)], np.int64)
    if a.scope == "touch":
        meta = json.loads(Path(a.meta).read_text())
        from w4lib import chk_singles
        ischk, _ = chk_singles(fc, Path(a.magna), meta)
        touch = np.zeros(M.K, bool)
        touch[M.lcls[ischk]] = True
        Tc = nh[touch[nh]]
        Oc = nh[~touch[nh]]
        loc = np.concatenate([Tc, Oc])
        t = len(Tc)
        pure = sum(1 for k in Tc if all(ischk[i] for i in M.members[k]))
        res["scope_info"] = dict(n_chk_singles=int(ischk.sum()), n_touch_classes=int(t),
                                 n_touch_classes_pure_chk=pure, n_other_classes=int(len(Oc)),
                                 n_harmless_members_chk=int(sum(ischk[i] for k in M.harmless for i in M.members[k])))
        log(f"scope touch {res['scope_info']}")
    else:
        loc, t = nh, len(nh)
    surv = []
    nsurv = [0]

    def sink(quads):
        G, y, C = M.set_sig(quads)
        ok = M.passes(G, y, C)
        if ok.any():
            surv.append(quads[ok].astype(np.int32))
            nsurv[0] += int(ok.sum())
            if nsurv[0] > a.max_surv:
                raise RuntimeError(f"filter survivors > --max-surv {a.max_surv:g}")

    t0 = time.perf_counter()
    n_coll = enum_quads(M, loc, t, a.buckets, a.chunk, sink, log)
    cand = np.concatenate(surv) if surv else np.zeros((0, 4), np.int32)
    res["enumerate"] = dict(n_G_collisions=n_coll, n_filter_survivors=int(len(cand)),
                            seconds=time.perf_counter() - t0, n_basis_cache=len(M._cache))
    log(f"enumerate {res['enumerate']}")
    if a.check_invalid:
        R, valid = M.reps(cand.astype(np.int64))
        cats = M.cat_tables()
        inv = np.nonzero(~valid)[0]
        pos = [int(t) for t in inv if measure(cats, [int(x) for x in cand[t]])[0] > 0.5]
        res["check_invalid"] = dict(n_candidates=int(len(cand)), n_invalid=int(len(inv)),
                                    n_invalid_with_valid_combo=len(pos),
                                    examples=[cand[t].tolist() for t in pos[:20]])
        log(f"check_invalid {res['check_invalid']}")
    if a.count_only or a.check_invalid:
        res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None
        out.write_text(json.dumps(res, indent=1, default=str))
        return
    # ---- (a) magna exact decision
    t0 = time.perf_counter()
    R, valid = M.reps(cand.astype(np.int64))
    rows, cv = R[valid], cand[valid]
    acc, err = evaluate(fc, rows, a.workers) if len(rows) else (np.zeros(0), np.zeros(0))
    cats = M.cat_tables()
    mal = np.nonzero(err > 0)[0]
    hits = []
    n_mal = 0
    mass = 0.0
    for i in mal:
        N = measure(cats, [int(x) for x in cv[i]])
        n_mal += int(round(N[0]))
        mass += N[1] * err[i]
        hits.append(dict(classes=cv[i].tolist(), acceptance=float(acc[i]), accept_and_wrong=float(err[i]),
                         n_quads=int(round(N[0])), mass=float(N[1] * err[i] * fc.p_none),
                         example=[mf._desc(fc, int(x)) for x in rows[i]], idx=[int(x) for x in rows[i]]))
    # member-replacement check: every malignant class quadruple + 2000 random candidates
    vrng = np.random.default_rng(a.seed + 1)
    vi = list(mal) + (list(vrng.choice(len(rows), min(2000, len(rows)), replace=False)) if len(rows) else [])
    nv = nbad = 0
    for i in vi:
        rr = []
        for _ in range(a.verify_members):
            pick = [int(vrng.choice(M.members[int(c)])) for c in cv[i]]
            if len({int(fc.cat[x]) for x in pick}) == 4:
                rr.append(pick)
        if rr:
            x, y = fc.evaluate(np.array(rr, np.int64))
            nv += len(rr)
            nbad += int(((x != acc[i]) | (y != err[i])).sum())
    res["typeA"] = dict(n_candidates_valid=int(valid.sum()), n_candidates_invalid_cat=int((~valid).sum()),
                        n_candidates_accepting=int((acc > 0).sum()), n_malignant_class_quads=len(mal),
                        n_malignant=n_mal, accept_wrong_mass=mass * fc.p_none,
                        member_verify=dict(n=nv, mismatch=nbad), t_eval=time.perf_counter() - t0,
                        hits=sorted(hits, key=lambda h: -h["mass"]))
    log(f"typeA {({k: v for k, v in res['typeA'].items() if k != 'hits'})}")
    # ---- (b) harmless class + malignant triple
    tb = dict(n_malignant=0, accept_wrong_mass=0.0, n_rows_checked=0, mismatch=0, triples=[])
    if a.w3x:
        w3 = json.loads(Path(a.w3x).read_text())
        assert w3["n_linear_classes"] == M.K, "the w3 linear-class count disagrees with this model"
        for h in w3.get("hits", []):
            tri = [int(x) for x in h["classes"]]
            assert [int(M.lcls[i]) for i in h["idx"]] == tri, "the w3 class numbering disagrees with this model"
            e3 = float(h["accept_and_wrong"])
            for hc in M.harmless:
                N = measure(cats, [hc] + tri)
                tb["n_malignant"] += int(round(N[0]))
                tb["accept_wrong_mass"] += float(N[1] * e3 * fc.p_none)
                rr = [[x] + h["idx"] for x in M.members[hc]
                      if int(fc.cat[x]) not in {int(fc.cat[i]) for i in h["idx"]}]
                if rr:
                    x, y = fc.evaluate(np.array(rr, np.int64))
                    tb["n_rows_checked"] += len(rr)
                    tb["mismatch"] += int(((y != e3)).sum())
            tb["triples"].append(dict(classes=tri, err3=e3, example=h["example"]))
        tb["n_w3_triples"] = len(tb["triples"])
    res["typeB"] = tb
    E4 = res["typeA"]["accept_wrong_mass"] + tb["accept_wrong_mass"]
    res.update(A0=a.A0, p_none=fc.p_none, w4_n_malignant=n_mal + tb["n_malignant"], E4=E4, delta4=E4 / a.A0,
               t_total=time.perf_counter() - T0,
               peak_rss_MB_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None,
               peak_rss_MB_children=(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
                                     if resource else None))
    out.write_text(json.dumps(res, indent=1, default=str))
    log(json.dumps({k: v for k, v in res.items() if k not in ("typeA", "typeB")}, default=str))
    log(f"typeB {({k: v for k, v in tb.items() if k != 'triples'})}")


if __name__ == "__main__":
    main()
