# Brute-force gate over frame-equivalence classes: before a new circuit first uses class dedup,
# member pairs are compared brute-forced pairwise and must match the class representatives
# bit-for-bit. Driven as a subprocess by catm3z_verify.py.
"""Brute-force gate over frame-equivalence classes (the magna-perf rule: before a new circuit's
first use of dedup, compare pairs brute-forced; results must be bit-identical).

Organized by class rows: for each selected class a, first evaluate all class-representative pairs
(a, b >= a), then hand every member i of a and every member j of classes >= a (different noise
category, i != j) to magna directly (brute), comparing the brute (acc, err) bit-for-bit against the
class-representative result. --row-frac 1 means all member pairs (full brute). Multiprocessing
(fork where available, spawn otherwise; each worker compiles its own copy).

    python -I gate_brute.py [--variant <dir>] --magna X.base.magna --nobs 6 \
        --row-frac 1 --workers 4 --out gate.json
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

import os  # noqa: E402
_MA = Path(__file__).resolve().parents[3] / "magna_accel"  # magna_accel/ (this file lives in switching/checks/catm3z/)
sys.path.insert(0, str(_MA))
import magna_fast as mf  # noqa: E402
assert Path(mf.__file__).resolve().parent == _MA, f"magna_fast must come from {_MA}, got {mf.__file__}"

_G: dict = {}


def _rows(rows):
    fc, cls, members, rep, order, ptr = (_G[k] for k in ("fc", "cls", "members", "rep", "order", "ptr"))
    K = len(members)
    n_brute = n_rep = n_bad = n_skip = 0
    bad = []
    for a in rows:
        b = np.arange(a, K)
        ra = np.full(len(b), rep[a])
        rb = rep[b].copy()
        badrep = (fc.cat[ra] == fc.cat[rb]) | (ra == rb)
        valid = np.ones(len(b), bool)
        for t in np.nonzero(badrep)[0]:
            r = mf._find_rep(fc, members, a, int(b[t]))
            if r is None:
                valid[t] = False
            else:
                ra[t], rb[t] = r
        acc_c = np.full(len(b), np.nan)
        err_c = np.full(len(b), np.nan)
        if valid.any():
            x, y = fc.evaluate(np.stack([ra[valid], rb[valid]], 1))
            acc_c[valid], err_c[valid] = x, y
        n_rep += int(valid.sum())
        J = order[ptr[a]:]
        for i in members[a]:
            jj = J[(J != i) & (fc.cat[J] != fc.cat[i]) & ((cls[J] != a) | (J > i))]
            if len(jj) == 0:
                continue
            x, y = fc.evaluate(np.stack([np.full(len(jj), i), jj], 1))
            n_brute += len(jj)
            k = cls[jj] - a
            same = (x == acc_c[k]) & (y == err_c[k])
            if not same.all():
                for t in np.nonzero(~same)[0][:5]:
                    bad.append(dict(i=mf._desc(fc, int(i)), j=mf._desc(fc, int(jj[t])), brute=[float(x[t]), float(y[t])],
                                    cls=[int(a), int(cls[jj[t]])], rep=[float(acc_c[k[t]]), float(err_c[k[t]])]))
                n_bad += int((~same).sum())
    return dict(n_brute=n_brute, n_rep=n_rep, n_bad=n_bad, bad=bad[:50])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=os.environ.get("MAGNA_ACCEL_VARIANT"),
                    help="separately built variant directory (build_native.sh output); default = env "
                         "MAGNA_ACCEL_VARIANT, else the installed magna wheel")
    ap.add_argument("--magna", required=True)
    ap.add_argument("--nobs", type=int, required=True)
    ap.add_argument("--row-frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mf.use_variant(a.variant)
    t0 = time.perf_counter()
    fc = mf.FastCircuit(a.magna, nobs=a.nobs)
    fk = mf.FrameKeys(fc)
    cls, members, _ = mf.classes(fk)
    K = len(members)
    order = np.argsort(cls, kind="stable")
    ptr = np.searchsorted(cls[order], np.arange(K + 1))
    rep = np.array([m[0] for m in members], np.int64)
    rows = list(range(K))
    if a.row_frac < 1:
        rng = np.random.default_rng(a.seed)
        rows = sorted(rng.choice(K, max(1, int(round(K * a.row_frac))), replace=False).tolist())
    t1 = time.perf_counter()
    nt = max(1, min(len(rows), 4 * max(1, a.workers) * 8))
    tasks = [rows[s::nt] for s in range(nt)]
    _G.update(fc=fc, cls=cls, members=members, rep=rep, order=order, ptr=ptr)
    if a.workers <= 1:
        parts = [_rows(t) for t in tasks]
    else:
        import multiprocessing as mp
        path, task = fc.path, fc.comp.task["raw"]

        def init():
            _G["fc"] = mf.FastCircuit(path, task=task)
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(a.workers, initializer=init) as pool:
            parts = pool.map(_rows, tasks, chunksize=1)
    t2 = time.perf_counter()
    n_all = int(sum(len(m) for m in members))
    res = dict(magna=a.magna, has_batch=fc.has_batch, n_singles=fc.n, n_classes=K, n_rows=len(rows), row_frac=a.row_frac,
               rows_members=int(sum(len(members[r]) for r in rows)), n_members=n_all,
               n_brute_pairs=sum(p["n_brute"] for p in parts), n_class_pairs=sum(p["n_rep"] for p in parts),
               n_mismatch=sum(p["n_bad"] for p in parts), mismatch_examples=[b for p in parts for b in p["bad"]][:50],
               seconds=dict(setup=t1 - t0, check=t2 - t1), workers=a.workers,
               peak_rss_MB_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None,
               peak_rss_MB_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 if resource else None)
    res["gate_pass"] = res["n_mismatch"] == 0 and res["n_brute_pairs"] > 0
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "mismatch_examples"}))


if __name__ == "__main__":
    main()
