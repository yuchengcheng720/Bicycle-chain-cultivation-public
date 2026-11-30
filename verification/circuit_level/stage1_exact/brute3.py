"""Weight-3 per-member direct-judgment cross-check: fix a single fault i, hand every legal triple
containing i (j < k, three distinct categories) to magna one by one, and compare item by item with
the class-triple results: a brute err>0 triple's class key must be in the hit table with the same
(acc, err); a brute err=0 triple's class key must not be in the hit table.

    python brute3.py <tag> <magna-path>     (reads out/<tag>.json, writes out/<tag>_brute3.json)
"""
import json
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "magna_accel"))
import magna_fast as mf  # noqa: E402

tag, magna = sys.argv[1], sys.argv[2]
R = json.load(open(HERE / "out" / f"{tag}.json"))

def job(i):
    fc = mf.FastCircuit(magna, nobs=1); fk = mf.FrameKeys(fc); cls, members, _ = mf.classes(fk); K = len(members)
    hit = {}
    for h in R["w3_hits"]:
        x, y, z = h["classes"]; hit[(x * K + y) * K + z] = (h["acc"], h["err"])
    keys = np.array(sorted(hit), np.int64); vals = np.array([hit[k] for k in keys])
    ok = np.array([c != fc.cat[i] for c in fc.cat]); ok[i] = False
    idx = np.nonzero(ok)[0]
    J, Kk = np.triu_indices(len(idx), 1); J, Kk = idx[J], idx[Kk]
    s = fc.cat[J] != fc.cat[Kk]; J, Kk = J[s], Kk[s]
    t0 = time.perf_counter()
    acc, err = fc.evaluate(np.stack([np.full(len(J), i), J, Kk], 1))
    dt = time.perf_counter() - t0
    c = np.sort(np.stack([np.full(len(J), cls[i]), cls[J], cls[Kk]], 1), 1).astype(np.int64)
    q = (c[:, 0] * K + c[:, 1]) * K + c[:, 2]
    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1); inhit = keys[pos] == q
    e = err > 0
    good = bool(np.all(inhit[e]) and np.all(vals[pos[e], 0] == acc[e]) and np.all(vals[pos[e], 1] == err[e]) and not np.any(inhit[~e]))
    return dict(i=int(i), desc=mf._desc(fc, int(i)), n_triples=int(len(J)), n_mal=int(e.sum()), identical=good,
                n_bad=int((~inhit[e]).sum() + inhit[~e].sum()), seconds=dt)

fc = mf.FastCircuit(magna, nobs=1)
d = {mf._desc(fc, k): k for k in range(fc.n)}
pick = []
for h in R["w3_hits"][:40]:
    for r in h["rep"]:
        if r not in pick: pick.append(r)
pick = pick[:4]
rng = np.random.default_rng(11); pick += [int(x) for x in rng.choice(fc.n, 4, replace=False)]
if "fork" in mp.get_all_start_methods():
    with mp.get_context("fork").Pool(8) as p:
        out = p.map(job, pick, chunksize=1)
else:
    out = [job(i) for i in pick]
for o in out: print(o)
outpath = HERE / "out" / f"{tag}_brute3.json"
if outpath.exists():
    raise SystemExit(f"{outpath} already exists, refusing to overwrite")
outpath.write_text(json.dumps(out, indent=1))
print("ALL", all(o["identical"] for o in out), sum(o["n_triples"] for o in out))
