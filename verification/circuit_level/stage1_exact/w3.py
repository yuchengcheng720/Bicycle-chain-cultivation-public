"""Uniform-noise true-T circuit: brute gate (per-pair weight 2) + full exact weights 0/1/2/3
(frame-equivalence-class dedup, inclusion-exclusion counting), acceptance mass and
accept-and-wrong mass.

    python w3.py --magna out/circ/X_T.magna --tag X --workers 8 [--ref fixture.ref.json]

Writes out/<tag>.json next to this script. delta(1-F)_w = p_none * mass_err_w / keep_to_w3
(the REPORT convention: combination probability p_none * prod w_i with w_i = p_i/(1-P_c)).
"""
import argparse
import json
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "magna_accel"))
import magna_fast as mf  # noqa: E402
import gate  # noqa: E402

_G = {}

def rows_worker(ab):
    fc, tc = _G["fc"], _G["tc"]; ct = tc.ct; m = ct.m
    tot = np.zeros(m); mass_e = np.zeros(m); mass_a = np.zeros(m); n_mal = n_eval = 0; hits = []
    for a, b in ab:
        N = tc.row(a, b)
        cnt = np.rint(N[0]).astype(np.int64); ok = cnt > 0
        if not ok.any(): continue
        cc = np.arange(b, ct.K)[ok]; Nk = N[:, ok]; tot += Nk.sum(1)
        ra = np.full(len(cc), ct.rep[a]); rb = np.full(len(cc), ct.rep[b]); rc = ct.rep[cc]
        bad = (ra == rb) | (rb == rc) | (ra == rc) | (fc.cat[ra] == fc.cat[rb]) | (fc.cat[rb] == fc.cat[rc]) | (fc.cat[ra] == fc.cat[rc])
        for t in np.nonzero(bad)[0]:
            ra[t], rb[t], rc[t] = mf._find_rep3(fc, ct.members, a, b, int(cc[t]))
        acc, err = fc.evaluate(np.stack([ra, rb, rc], 1)); n_eval += len(cc)
        mass_a += (Nk * acc).sum(1)
        e = err > 0
        if e.any():
            n_mal += int(cnt[ok][e].sum()); mass_e += (Nk[:, e] * err[e]).sum(1)
            for t in np.nonzero(e)[0]:
                hits.append((int(a), int(b), int(cc[t]), float(acc[t]), float(err[t]), Nk[:, t].tolist(),
                             [int(ra[t]), int(rb[t]), int(rc[t])]))
    return dict(tot=tot, mass_e=mass_e, mass_a=mass_a, n_mal=n_mal, n_eval=n_eval, hits=hits)

def init(path, nobs, tc):
    _G["fc"] = mf.FastCircuit(path, nobs=nobs)
    _G["tc"] = tc

def e3(x):
    p1, p2, p3 = x.sum(), (x * x).sum(), (x ** 3).sum()
    return (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--magna", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--nobs", type=int, default=1); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ref", default=None); ap.add_argument("--check", type=int, default=20000)
    a = ap.parse_args()
    outdir = HERE / "out"; outdir.mkdir(exist_ok=True)
    outpath = outdir / f"{a.tag}.json"
    if outpath.exists():
        raise SystemExit(f"{outpath} already exists, refusing to overwrite")
    T0 = time.perf_counter()
    # record the magna build without the interpreter-local install path (portable run records)
    mi = dict(mf.magna_info()); mi["file"] = f'magna {mi.get("distribution_version", "?")} wheel'
    res = dict(tag=a.tag, magna=a.magna, magna_info=mi)
    fc = mf.FastCircuit(a.magna, nobs=a.nobs); fk = mf.FrameKeys(fc)
    w = fc.prob / (1 - fc.pcat[fc.cat])
    # 1. brute gate
    ref = json.loads(Path(a.ref).read_text()) if a.ref else None
    t0 = time.perf_counter()
    g = gate.run_gate(fc, fk=fk, ref=ref, brute=True, loop=False, workers=1)
    res["gate"] = {k: v for k, v in g.items() if k not in ("vec",)}; res["gate"]["vec"] = {k: v for k, v in g["vec"].items() if k != "hits"}
    if isinstance(res["gate"].get("magna_module"), str) and (
            "/" in res["gate"]["magna_module"] or "\\" in res["gate"]["magna_module"]):
        res["gate"]["magna_module"] = res["magna_info"]["file"]
    res["gate"]["seconds"] = time.perf_counter() - t0
    print("GATE", g["gate_pass"], g.get("per_pair_identical"), g["vec"]["w2_n_malignant"], flush=True)
    if not g["gate_pass"]:
        outpath.write_text(json.dumps(res, indent=1, default=str)); sys.exit("gate fail")
    # weights 0/1
    acc0, err0 = fc.evaluate([[]]) if False else fc.evaluate(np.full((1, 1), -1, np.int64))
    acc1, err1 = fc.evaluate([[i] for i in range(fc.n)])
    res["w0"] = dict(acc=float(acc0[0]), err=float(err0[0]))
    res["w1"] = dict(n_mal=int((err1 > 0).sum()), mass_acc=float(np.sum(w * acc1)), mass_err=float(np.sum(w * err1)))
    # weight 2 (vec, with acceptance mass)
    import multiprocessing as mp
    has_fork = "fork" in mp.get_all_start_methods()
    meas = np.stack([np.ones(fc.n), w])
    v = mf.exhaustive_w2_vec(fc, fk, meas, workers=a.workers if has_fork else 1)
    ct = v["class_table"]
    # weight-2 acceptance mass: recomputed (vec does not return the acc mass) -- class-pair enumeration
    acc_c, _ = v["acc_class"], v["err_class"]
    mass_a2 = 0.0; tot2 = 0.0
    for aa in range(ct.K):
        P = ct.V[:, aa:aa + 1] * ct.V[:, aa:] - ct.row_overlap(aa)[:, aa:]; P[:, 0] *= 0.5
        ok = np.rint(P[0]) > 0
        if not ok.any(): continue
        bb = np.arange(aa, ct.K)[ok]
        ra = np.full(len(bb), ct.rep[aa]); rb = ct.rep[bb]
        bad = (fc.cat[ra] == fc.cat[rb]) | (ra == rb)
        for t in np.nonzero(bad)[0]:
            ra[t], rb[t] = mf._find_rep(fc, ct.members, aa, int(bb[t]))
        acc, err = fc.evaluate(np.stack([ra, rb], 1))
        mass_a2 += float((P[1, ok] * acc).sum()); tot2 += P[0, ok].sum()
    res["w2"] = dict(n_mal=v["n_malignant"], n_pairs=v["tot"][0], mass_err=v["mass"][1], mass_acc=mass_a2,
                     n_class_pairs=v["n_class_pairs_evaluated"],
                     hits=[dict(classes=h[:2], acc=h[2], err=h[3], n=int(round(h[4][0])), w=h[4][1], ex=h[5:]) for h in v["hits"]])
    print("w2", res["w2"]["n_mal"], res["w2"]["mass_err"] * fc.p_none, flush=True)
    # 2. weight 3
    tc = mf.TripleCounter(ct); K = ct.K
    ab = [(x, y) for x in range(K) for y in range(x, K)]
    tasks = [ab[s::max(1, a.workers * 16)] for s in range(max(1, a.workers * 16))]
    _G.update(tc=tc, path=a.magna, nobs=a.nobs)
    t0 = time.perf_counter()
    ctx = mp.get_context("fork" if has_fork else "spawn")
    with ctx.Pool(a.workers, initializer=init, initargs=(a.magna, a.nobs, tc)) as pool:
        parts = pool.map(rows_worker, tasks, chunksize=1)
    t3 = time.perf_counter() - t0
    _G["fc"] = fc
    tot = sum(p["tot"] for p in parts); hits = [h for p in parts for h in p["hits"]]
    ncat = np.bincount(fc.cat, minlength=fc.ncat).astype(float); wcat = np.bincount(fc.cat, weights=w, minlength=fc.ncat)
    res["w3"] = dict(seconds=t3, n_class_triples=sum(p["n_eval"] for p in parts), n_triples=tot[0], n_triples_e3=e3(ncat),
                     w_sum=tot[1], w_sum_e3=e3(wcat),
                     count_check_pass=bool(abs(tot[0] - e3(ncat)) < 0.5 and abs(tot[1] - e3(wcat)) <= 1e-9 * e3(wcat)),
                     n_mal=sum(p["n_mal"] for p in parts), mass_err=float(sum(p["mass_e"] for p in parts)[1]),
                     mass_acc=float(sum(p["mass_a"] for p in parts)[1]), n_hit_class_triples=len(hits))
    print("w3", {k: v for k, v in res["w3"].items()}, flush=True)
    # 3. spot checks: random member triples vs class representatives; directed checks on hit class triples
    rng = np.random.default_rng(7); cls = ct.cls
    mem = []
    while len(mem) < a.check:
        i, j, k = (int(x) for x in rng.integers(0, fc.n, 3))
        if len({int(fc.cat[i]), int(fc.cat[j]), int(fc.cat[k])}) == 3: mem.append((i, j, k))
    reps = [mf._find_rep3(fc, ct.members, *sorted((int(cls[i]), int(cls[j]), int(cls[k])))) for i, j, k in mem]
    am, em = fc.evaluate(mem); ar, er = fc.evaluate(reps)
    res["check_random"] = dict(n=len(mem), identical=bool(np.array_equal(am, ar) and np.array_equal(em, er)),
                               n_err=int((em > 0).sum()), n_acc=int((am > 0).sum()))
    mt, rt = [], []
    for (x, y, z, acc_h, err_h, _, _r) in hits:
        Mx, My, Mz = ct.members[x], ct.members[y], ct.members[z]; got = tries = 0
        while got < 30 and tries < 3000:
            tries += 1
            i, j, k = int(rng.choice(Mx)), int(rng.choice(My)), int(rng.choice(Mz))
            if len({i, j, k}) == 3 and len({int(fc.cat[i]), int(fc.cat[j]), int(fc.cat[k])}) == 3:
                mt.append((i, j, k)); rt.append((acc_h, err_h)); got += 1
    if mt:
        am, em = fc.evaluate(mt); rt = np.array(rt)
        res["check_hits"] = dict(n=len(mt), identical=bool(np.array_equal(am, rt[:, 0]) and np.array_equal(em, rt[:, 1])))
    # summary
    pn = fc.p_none
    keep3 = pn * (res["w0"]["acc"] + res["w1"]["mass_acc"] + res["w2"]["mass_acc"] + res["w3"]["mass_acc"])
    keep1 = pn * (res["w0"]["acc"] + res["w1"]["mass_acc"])
    E = {k: pn * res[k]["mass_err"] for k in ("w1", "w2", "w3")}
    res["summary"] = dict(n_singles=fc.n, n_classes=K, p_none=pn, keep_first_order=keep1, keep_to_w3=keep3,
                          accept_wrong=E, accept_wrong_total=sum(E.values()),
                          delta_1mF={k: (E[k] / keep3 if E[k] else 0.0) for k in E})
    res["w3_hits"] = [dict(classes=h[:3], acc=h[3], err=h[4], n=int(round(h[5][0])), w=h[5][1], rep=h[6],
                           rep_desc=[mf._desc(fc, r) for r in h[6]]) for h in sorted(hits, key=lambda h: -h[5][1] * h[4])]
    res["seconds_total"] = time.perf_counter() - T0
    res["peak_rss_MB_parent"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                                  if resource else None)
    res["peak_rss_MB_children_max"] = (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
                                       if resource else None)
    outpath.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["summary"]), res["check_random"], res.get("check_hits"), res["seconds_total"])

if __name__ == "__main__":
    main()
