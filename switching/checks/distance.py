"""Circuit distance check (p_init = 0): exact enumeration of wt1 / wt2 / n3 / P3 on exact DEM
mechanism signatures (plus plog's P4).

CLI (from the switching/ directory):
  python checks/distance.py [--l 3] [--rounds 3] [--p 1e-3] [--no-plog] [--no-stim]

Why p_init = 0: E(p_init) Zbar is by construction a weight-1 undetectable logical (the stage-1
residual); with p_init > 0, wt1 = 2l, which does not mean the circuit fails.

Conventions: the DEM is not decomposed (decompose_errors=False); mechanisms sharing the same
(detector set, observable set) are merged into one "signature" with probabilities combined
(q <- q + p - 2qp, as in plog). Signatures are keyed by exact bitmasks (Python ints).
  wt1 = number of signatures with empty detector set and nonempty observables;
  wt2 = number of signature pairs with equal detector sets (unique keys => distinct observables
        => their sum is undetectable and nontrivial);
  n3 / P3 = number / sum of p_i p_j p_k over triples of distinct signatures with detector xor 0
        and observable xor nonzero (the leading order when wt1 = wt2 = 0).
wt1 = wt2 = 0 and n3 > 0 <=> the circuit distance is exactly 3 (in the DEM-mechanism sense); this
script's enumeration is exhaustive and exact to the bit => an exact proof.

plog (checks/_plog.py) hash properties (verified by reading the source):
  every signature carries a random 64-bit linear hash H = XOR R[det]. P3: for every pair (i<j) the
  hash H_i XOR H_j pre-screens in a hash table, but the third signature k is taken from
  `bydet[d_i ^ d_j]` -- a dict keyed by the exact detector bitmask, with k > j and the observable
  xor judged on exact bitmasks. The linear hash has no false negatives
  (d_k = d_i ^ d_j => H_k = H_i ^ H_j); false positives are filtered by the exact dict => plog's
  n3/P3 are themselves exact and exhaustive (each triple counted exactly once as i<j<k). P4
  likewise: buckets on H_a ^ H_b then regroups by exact d_a ^ d_b, l_a ^ l_b, valid given
  wt1 = wt2 = 0 (split pairs share no index). This script additionally runs a pure-dictionary
  exact enumeration of n3/P3 without any hashing and reconciles the two (they must be bit-equal).
stim search_for_undetectable_logical_errors is a cross-check only (heuristic, not exhaustive).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def signatures(dem) -> dict:
    """{(det bitmask, obs bitmask): combined probability}; mechanisms with both empty are skipped."""
    P: dict = {}
    for e in dem.flattened():
        if e.type != "error":
            continue
        det = obs = 0
        for t in e.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        if det == 0 and obs == 0:
            continue
        p = e.args_copy()[0]
        q = P.get((det, obs), 0.0)
        P[(det, obs)] = q + p - 2 * q * p
    return P


def exact_low_weight(P: dict) -> dict:
    """Pure-dictionary exact enumeration of wt1 / wt2 / n3 / P3 (no hashing)."""
    wt1 = sum(1 for (d, o) in P if d == 0 and o)
    keys = [k for k in P if k[0] != 0]
    d = [k[0] for k in keys]
    lg = [k[1] for k in keys]
    p = [P[k] for k in keys]
    bydet: dict = {}
    for i, x in enumerate(d):
        bydet.setdefault(x, []).append(i)
    wt2 = sum(len(v) * (len(v) - 1) // 2 for v in bydet.values())
    n3, P3, witness = 0, 0.0, None
    n = len(d)
    for i in range(n - 2):
        di, li, pi = d[i], lg[i], p[i]
        for j in range(i + 1, n - 1):
            ks = bydet.get(di ^ d[j])
            if ks is None:
                continue
            lij = li ^ lg[j]
            for k in ks:
                if k > j and (lij ^ lg[k]):
                    n3 += 1
                    P3 += pi * p[j] * p[k]
                    if witness is None:
                        witness = (keys[i], keys[j], keys[k])
    return dict(n_sig=n, wt1=wt1, wt2=wt2, n3=n3, P3=P3, witness=witness)


def plog_run(circ) -> dict:
    """plog's hash-prescreened enumeration (checks/_plog.py): P1 / n_sig / n3 / P3 / n4 / P4."""
    from checks import _plog
    return _plog.run(circ)


def stim_side(circ) -> dict:
    """stim heuristic cross-check: shortest undetectable logical length found by
    search_for_undetectable_logical_errors (not exhaustive)."""
    try:
        errs = circ.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=4, dont_explore_edges_with_degree_above=4,
            dont_explore_edges_increasing_symptom_degree=False, canonicalize_circuit_errors=True)
        return dict(length=len(errs))
    except Exception as ex:   # noqa: BLE001  a failed cross-check is only recorded
        return dict(error=f"{type(ex).__name__}: {ex}"[:300])


def check(l: int = 3, rounds: int = 3, p: float = 1e-3, use_plog: bool = True, use_stim: bool = True,
          noise: str = "uniform") -> dict:
    from routes.route1 import build_route1
    t0 = time.time()
    sw = build_route1(p=p, p_init=0.0, l=l, rounds=rounds, version="stim", noise=noise)
    dem = sw.circuit.detector_error_model(decompose_errors=False)
    P = signatures(dem)
    ex = exact_low_weight(P)
    out = dict(route=1, l=l, rounds=rounds, p=p, p_init=0.0, noise=noise, dem_errors=dem.num_errors,
               num_detectors=dem.num_detectors, **{k: v for k, v in ex.items() if k != "witness"})
    w = ex["witness"]
    out["witness_n3"] = None if w is None else [dict(dets=[b for b in range(dem.num_detectors) if (dd >> b) & 1],
                                                     obs=[b for b in range(sw.num_observables) if (oo >> b) & 1])
                                                for dd, oo in w]
    if ex["wt1"] == 0 and ex["wt2"] == 0:
        out["distance"] = 3 if ex["n3"] > 0 else ">=4"
    else:
        out["distance"] = 1 if ex["wt1"] else 2
    out["proof"] = "exact exhaustive enumeration on exact DEM signatures (no hashing)"
    out["t_exact_s"] = round(time.time() - t0, 2)
    if use_plog:
        t1 = time.time()
        r = plog_run(sw.circuit)
        out["plog"] = dict(r, t_s=round(time.time() - t1, 2),
                           agrees=bool(r["n3"] == ex["n3"] and abs(r["P3"] - ex["P3"]) <= 1e-12 * max(ex["P3"], 1e-300)
                                       and r["P1"] == 0.0
                                       and r["n_sig"] == ex["n_sig"]),
                           note="P4 valid only if wt1 = wt2 = 0")
    if use_stim:
        out["stim_search"] = stim_side(sw.circuit)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--p", type=float, default=1e-3)
    ap.add_argument("--noise", choices=("uniform",), default="uniform")
    ap.add_argument("--no-plog", action="store_true")
    ap.add_argument("--no-stim", action="store_true")
    a = ap.parse_args()
    r = check(a.l, a.rounds, a.p, not a.no_plog, not a.no_stim, noise=a.noise)
    print(json.dumps(r, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
