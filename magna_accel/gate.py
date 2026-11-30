"""Brute gate: full weight-1 / weight-2 cross-check of frame-equivalence-class dedup (exhaustive_w2_vec /
exhaustive_w2) against direct per-pair evaluation (brute_w2).

A new circuit must pass this gate (weight-2 per-pair identity) before equivalence-class dedup is used on it for
the first time; weight-3 dedup has only been spot checked.

    python magna_accel/gate.py --magna X.magna --nobs 1 [--ref enum_X.json] [--keep 0.68837] --out gate.json
    [--variant <output dir of build_native.sh>] [--allow-slow] [--no-brute] [--no-loop]

Three algorithms on the same circuit:
  brute: every unordered pair from different noise categories evaluated individually by magna (batch entry);
  loop : exhaustive_w2 (equivalence classes + same-row merging + memoization);
  vec  : exhaustive_w2_vec (equivalence-class pairs evaluated one by one, vectorized counting).
Gate (gate_pass): every single fault evaluated individually equals its class representative; every brute pair
(acc, err) is bitwise identical to the vec class-pair result; when --ref is given, additionally the malignant
combination count, the combination count, and the accept-and-wrong mass (relative 1e-12) match the reference, and
every hit pair of the reference re-evaluated gives a bitwise-identical (acc, err).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import resource                                       # POSIX only; absent on Windows, peak_rss_MB records None
except ImportError:
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import magna_fast as mf  # noqa: E402


def run_gate(fc, fk=None, ref: dict | None = None, keep: float | None = None, brute: bool = True,
             loop: bool = True, workers: int = 1) -> dict:
    """Run the brute gate on a compiled FastCircuit; returns the result dict (including gate_pass, per_pair_identical,
    and more)."""
    res = dict(magna=fc.path, magna_module=mf._m().__file__, has_batch=fc.has_batch, n_singles=fc.n,
               compile_s=fc.compile_s, p_none=fc.p_none)
    w = fc.prob / (1 - fc.pcat[fc.cat])
    t0 = time.perf_counter()
    if fk is None:
        fk = mf.FrameKeys(fc)
    res["keys_s"] = time.perf_counter() - t0
    acc1, err1 = fc.evaluate([[i] for i in range(fc.n)])
    a0_first = fc.p_none * (1 + float(np.sum(w * acc1)))
    A = keep if keep else a0_first
    res.update(a0_first_order=a0_first, a0_used=A, w1_n_malignant=int((err1 > 0).sum()))
    meas = np.stack([np.ones(fc.n), w, fc.prob])
    t0 = time.perf_counter()
    v = mf.exhaustive_w2_vec(fc, fk, meas, workers=workers, store=brute)
    tv = time.perf_counter() - t0
    cls = v["class_table"].cls
    res["singles_class_identical"] = bool(np.array_equal(acc1, v["acc_class"][cls]) and
                                          np.array_equal(err1, v["err_class"][cls]))
    res["vec"] = dict(seconds=tv, n_classes=v["n_classes"], n_class_pairs_evaluated=v["n_class_pairs_evaluated"],
                      n_pairs=int(round(v["tot"][0])), w2_n_malignant=v["n_malignant"],
                      w2_accept_wrong_mass=v["mass"][1] * fc.p_none, w2_delta_1mF=v["mass"][1] * fc.p_none / A,
                      w2_delta_1mF_first_order=v["mass"][1] * fc.p_none / a0_first, workers=workers,
                      n_hit_class_pairs=len(v["hits"]),
                      hits=[dict(classes=h[:2], acceptance=h[2], accept_and_wrong=h[3], n_pairs=int(round(h[4][0])),
                                 example=h[5:]) for h in v["hits"]])
    if loop and fc.n < 20000:
        t0 = time.perf_counter()
        lp = mf.exhaustive_w2(fc, fk, a0=A)
        res["loop"] = dict(seconds=time.perf_counter() - t0, n_classes=lp["n_classes"], n_magna_calls=lp["n_magna_calls"],
                           n_pairs=lp["n_pairs"], w2_n_malignant=lp["w2_n_malignant"],
                           w2_accept_wrong_mass=lp["w2_accept_wrong_mass"], w2_delta_1mF=lp["w2_delta_1mF"])
    if brute:
        t0 = time.perf_counter()
        I, J, acc, err = mf.brute_w2(fc)
        tb = time.perf_counter() - t0
        e = err > 0
        mass = float(np.sum(w[I[e]] * w[J[e]] * err[e])) * fc.p_none
        res["brute"] = dict(seconds=tb, us_per_pair=1e6 * tb / max(1, len(I)), n_pairs=len(I),
                            w2_n_malignant=int(e.sum()), w2_accept_wrong_mass=mass, w2_delta_1mF=mass / A,
                            w2_delta_1mF_first_order=mass / a0_first)
        # per-pair cross-check: brute (I, J) -> class pair -> vec result
        rec = v["allrec"]
        K = v["n_classes"]
        code = rec[:, 0].astype(np.int64) * K + rec[:, 1].astype(np.int64)
        order = np.argsort(code)
        code_s = code[order]
        ca, cb = cls[I], cls[J]
        q = np.minimum(ca, cb) * K + np.maximum(ca, cb)
        pos = np.searchsorted(code_s, q)
        pc = np.minimum(pos, len(code_s) - 1)
        found = (pos < len(code_s)) & (code_s[pc] == q)
        pa = rec[order][pc]
        same = found & (pa[:, 2] == acc) & (pa[:, 3] == err)
        res["per_pair_identical"] = bool(same.all())
        res["per_pair_mismatch"] = int((~same).sum())
        if not same.all():
            bad = np.nonzero(~same)[0][:20]
            res["mismatch_examples"] = [dict(f1=mf._desc(fc, int(I[t])), f2=mf._desc(fc, int(J[t])),
                                             brute=[acc[t], err[t]], vec=pa[t, 2:].tolist(), found=bool(found[t]))
                                        for t in bad]
    gate = res["singles_class_identical"] and res.get("per_pair_identical", True)
    if ref is not None:
        desc = {mf._desc(fc, i): i for i in range(fc.n)}
        chk = []
        for h in ref.get("w2_hits", []):
            i, j = desc[h["f1"]], desc[h["f2"]]
            x, y = fc.evaluate([[i, j]])
            chk.append(float(x[0]) == h["acceptance"] and float(y[0]) == h["accept_and_wrong"])
        res["ref"] = dict(n_singles=ref["n_singles"], n_pairs=ref["n_pairs"], w1_n_malignant=ref["w1_n_malignant"],
                          w2_n_malignant=ref["w2_n_malignant"], w2_accept_wrong_mass=ref["w2_accept_wrong_mass"],
                          w2_delta_1mF_first_order=ref["w2_delta_1mF"],
                          ref_hits_reevaluated_identical=all(chk) if chk else None, n_ref_hits_checked=len(chk))
        g = res["vec"]
        gate = bool(gate and ref["n_singles"] == fc.n and ref["n_pairs"] == g["n_pairs"]
                    and ref["w1_n_malignant"] == res["w1_n_malignant"] and ref["w2_n_malignant"] == g["w2_n_malignant"]
                    and abs(ref["w2_accept_wrong_mass"] - g["w2_accept_wrong_mass"])
                    <= 1e-12 * max(1e-30, ref["w2_accept_wrong_mass"]) + 1e-25
                    and (all(chk) if chk else True))
    if "brute" in res:
        gate = bool(gate and res["brute"]["w2_n_malignant"] == res["vec"]["w2_n_malignant"]
                    and res["brute"]["n_pairs"] == res["vec"]["n_pairs"])
    res["gate_pass"] = bool(gate)
    res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default=None, help="output directory of build_native.sh (default: the installed magna)")
    ap.add_argument("--magna", required=True)
    ap.add_argument("--nobs", type=int, required=True)
    ap.add_argument("--ref", default=None, help="result JSON of the original per-pair enumeration reference")
    ap.add_argument("--keep", type=float, default=None, help="smoke keep value used for A (the denominator of Delta(1-F))")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-brute", action="store_true")
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--allow-slow", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mf.use_variant(a.variant)
    fc = mf.FastCircuit(a.magna, nobs=a.nobs, allow_slow=a.allow_slow)
    ref = json.loads(Path(a.ref).read_text()) if a.ref else None
    res = run_gate(fc, ref=ref, keep=a.keep, brute=not a.no_brute, loop=not a.no_loop, workers=a.workers)
    res["magna_info"] = mf.magna_info()
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: x for k, x in res.items() if k not in ("vec", "loop", "brute")}, default=str))
    print("GATE", "PASS" if res["gate_pass"] else "FAIL")
    sys.exit(0 if res["gate_pass"] else 1)


if __name__ == "__main__":
    main()
