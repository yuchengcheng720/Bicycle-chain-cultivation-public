# -*- coding: utf-8 -*-
"""Sec. II C of the paper (fault tolerance of code switching): exact circuit-level enumeration of
the minimum fault counts (p_init = 0, p = 1e-3, the noise model of App. E.1, the shipped circuits).

Usage (from this directory): python cl_enum.py <case> [--out out] [--no-dict] [--no-p4]
  case: R1L3 / R1L5 (the route-1 construction build_route1, l = 3 / 5, rounds = 3);
        R2W1a / R2W1b (route 2 CATM3_Z stim_ref, noise kept only in the first-switch round
                        ticks 1..10; "a" drops the noise on the cat qubits, "b" keeps all of it);
        R2W2a / R2W2b (same circuit, noise kept only from tick 14 to the end: tick 14 is the last
                        check step check:cat4, which also holds the Bell-pair resets (RX / R), and
                        the Bell CX follows in tick 15; "a" drops the cat-qubit noise, "b" keeps
                        all of it).
Each case writes out/<case>.json and refuses to overwrite an existing file.

Conventions: the DEM is not decomposed; mechanisms sharing a (detector set, observable set) are merged
into one exact signature (switching.checks.distance.signatures); ALL detectors count as postselection
conditions (including the first layer).
  wt1 / wt2 / n3: switching.checks.distance.exact_low_weight (pure dictionaries, no hashing);
  n3 / n4:        switching.checks._plog.run (64-bit hash prescreen + exact confirmation;
                  n4 is meaningful only when wt1 = wt2 = 0);
  n4 is additionally recomputed by n4_indep below (two independent 64-bit hashes = a 128-bit key,
  different seeds, exact bit-string confirmation inside each group).
Noise cropping (noise_window) counts by TICK (tick 0 = input, tick t >= 1 = params["step_labels"][t-1]):
noise instructions outside the window are deleted whole; one-qubit noise on an excluded qubit drops that
target, two-qubit noise drops the whole pair if either qubit is excluded.
"""
from __future__ import annotations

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
import stim

HERE = Path(__file__).resolve().parent          # verification/circuit_level/min_faults
ROOT = HERE.parents[2]                          # the repository root
sys.path.insert(0, str(ROOT))

from switching.checks.distance import signatures, exact_low_weight  # noqa: E402
from switching.checks import _plog  # noqa: E402

NOISE1 = {"DEPOLARIZE1", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1"}
NOISE2 = {"DEPOLARIZE2", "PAULI_CHANNEL_2"}


def noise_window(circ: stim.Circuit, lo: int, hi: int, exclude: set[int]) -> tuple[stim.Circuit, dict]:
    out = stim.Circuit()
    tick, kept, dropped = 0, 0, 0
    for ins in circ.flattened():       # iterating the flattened circuit (stim >= 1.14 dropped Circuit.flattening)
        name = ins.name
        if name == "TICK":
            tick += 1
            out.append(ins)
            continue
        if name not in NOISE1 and name not in NOISE2:
            if name in ("M", "MX", "MY", "MPP", "MR", "MRX") and ins.gate_args_copy():
                raise ValueError(f"probabilistic measurement {name} not handled by this script")
            out.append(ins)
            continue
        ts = [t.value for t in ins.targets_copy()]
        inwin = lo <= tick <= hi
        if name in NOISE1:
            keep = [q for q in ts if inwin and q not in exclude]
        else:
            keep = []
            for a, b in zip(ts[0::2], ts[1::2]):
                if inwin and a not in exclude and b not in exclude:
                    keep += [a, b]
        kept += len(keep) // (1 if name in NOISE1 else 2)
        dropped += (len(ts) - len(keep)) // (1 if name in NOISE1 else 2)
        if keep:
            out.append(name, keep, ins.gate_args_copy())
    return out, dict(noise_targets_kept=kept, noise_targets_dropped=dropped)


def n4_indep(P: dict) -> dict:
    """Weight-4 combination count given wt1 = wt2 = 0 and n3 = 0, independent of plog: a 128-bit key
    (two hash streams, seeds 7 and 11), grouped exactly by bit strings inside each hash bucket."""
    keys = [k for k in P if k[0] != 0]
    n = len(keys)
    if n == 0:
        return dict(n4=0, P4=0.0)
    ndet = max(k[0].bit_length() for k in keys)
    r1 = np.random.default_rng(7).integers(0, 2**63, size=ndet, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    r2 = np.random.default_rng(11).integers(0, 2**63, size=ndet, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    H1 = np.zeros(n, np.uint64)
    H2 = np.zeros(n, np.uint64)
    for i, (d, _) in enumerate(keys):
        b = 0
        while d:
            if d & 1:
                H1[i] ^= r1[b]
                H2[i] ^= r2[b]
            d >>= 1
            b += 1
    p = np.array([P[k] for k in keys])
    n4, P4 = 0, 0.0
    NB = 32
    for bucket in range(NB):                       # bucket by the top 5 bits of H1 to bound memory
        a_l, b_l, h1_l, h2_l = [], [], [], []
        for i in range(n - 1):
            x1 = H1[i + 1:] ^ H1[i]
            sel = np.nonzero((x1 >> np.uint64(59)).astype(np.int64) == bucket)[0]
            if sel.size:
                a_l.append(np.full(sel.size, i, np.int32))
                b_l.append((sel + i + 1).astype(np.int32))
                h1_l.append(x1[sel])
                h2_l.append(H2[i + 1:][sel] ^ H2[i])
        if not a_l:
            continue
        A = np.concatenate(a_l); B = np.concatenate(b_l); X1 = np.concatenate(h1_l); X2 = np.concatenate(h2_l)
        del a_l, b_l, h1_l, h2_l
        o = np.lexsort((X2, X1))
        A, B, X1, X2 = A[o], B[o], X1[o], X2[o]
        brk = np.nonzero((X1[1:] != X1[:-1]) | (X2[1:] != X2[:-1]))[0] + 1
        st = np.concatenate(([0], brk)); en = np.concatenate((brk, [X1.size]))
        for g in np.nonzero(en - st >= 2)[0].tolist():
            byd: dict = {}
            for t in range(st[g], en[g]):
                a, b = int(A[t]), int(B[t])
                dv = keys[a][0] ^ keys[b][0]
                lv = keys[a][1] ^ keys[b][1]
                byd.setdefault(dv, []).append((lv, p[a] * p[b]))
            for lst in byd.values():
                for u in range(len(lst)):
                    for v in range(u + 1, len(lst)):
                        if lst[u][0] != lst[v][0]:
                            n4 += 1
                            P4 += lst[u][1] * lst[v][1]
        del A, B, X1, X2
    assert n4 % 3 == 0, n4
    return dict(n4=n4 // 3, P4=P4 / 3)


def build(case: str):
    if case in ("R1L3", "R1L5"):
        from switching.routes.route1 import build_route1
        l = 3 if case == "R1L3" else 5
        sw = build_route1(p=1e-3, p_init=0.0, l=l, rounds=3, version="stim")
        return sw.circuit, dict(route=1, l=l, rounds=3,
                                builder="switching.routes.route1.build_route1(p=1e-3, p_init=0, l, rounds=3, version='stim')",
                                window="all faults", layers=sorted(set(sw.detector_layer.tolist())))
    from switching.routes.route2 import build_route2
    sw = build_route2(p=1e-3, p_init=0.0, l=5, rounds13=2, version="stim_ref")
    labs = sw.params["step_labels"]
    cat = set(range(52 * 5, 52 * 5 + 21 * 5))      # cat qubits 260..364 (see the route2 module header)
    if case.startswith("R2W1"):
        lo, hi = 1, labs.index("bc7:meas") + 1
    else:
        lo, hi = labs.index("check:cat4") + 1, len(labs)
    excl = cat if case.endswith("a") else set()
    circ, info = noise_window(sw.circuit, lo, hi, excl)
    return circ, dict(route=2, l=5, rounds13=2, check="catm3z", version="stim_ref",
                      builder="switching.routes.route2.build_route2(p=1e-3, p_init=0, l=5, rounds13=2, version='stim_ref')",
                      window=f"ticks {lo}..{hi} = {labs[lo-1]} .. {labs[hi-1]}",
                      exclude_cat_qubits=bool(excl), **info)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["R1L3", "R1L5", "R2W1a", "R2W1b", "R2W2a", "R2W2b"])
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--no-dict", action="store_true", help="skip the pure-dictionary n3 (slow on large circuits)")
    ap.add_argument("--no-p4", action="store_true", help="skip n4 (not needed when n3 > 0)")
    a = ap.parse_args()
    dst = Path(a.out) / f"{a.case}.json"
    if dst.exists():
        print(f"{dst} already exists, refusing to overwrite"); return 2
    t0 = time.time()
    circ, meta = build(a.case)
    dem = circ.detector_error_model(decompose_errors=False)
    P = signatures(dem)
    r = dict(case=a.case, p=1e-3, p_init=0.0, script="cl_enum.py", **meta,
             num_detectors=dem.num_detectors, num_observables=dem.num_observables, dem_errors=dem.num_errors,
             circuit_sha256=__import__("hashlib").sha256(str(circ).encode()).hexdigest())
    if not a.no_dict:
        ex = exact_low_weight(P)
        r.update(n_sig=ex["n_sig"], wt1=ex["wt1"], wt2=ex["wt2"], n3_dict=ex["n3"], P3_dict=ex["P3"])
    else:
        r.update(n_sig=sum(1 for k in P if k[0]), wt1=sum(1 for (d, o) in P if d == 0 and o))
        bydet: dict = {}
        for k in P:
            if k[0]:
                bydet[k[0]] = bydet.get(k[0], 0) + 1
        r["wt2"] = sum(v * (v - 1) // 2 for v in bydet.values())
    r["t_dict_s"] = round(time.time() - t0, 1)
    t1 = time.time()
    pl = _plog.run(circ)
    r["plog"] = dict(pl, t_s=round(time.time() - t1, 1))
    if "n3_dict" in r:
        r["n3_agree"] = bool(pl["n3"] == r["n3_dict"])
    if not a.no_p4 and r["wt1"] == 0 and r["wt2"] == 0 and pl["n3"] == 0:
        t2 = time.time()
        r["n4_indep"] = dict(n4_indep(P), t_s=round(time.time() - t2, 1))
        r["n4_agree"] = bool(abs(pl["n4"] - r["n4_indep"]["n4"]) < 1e-6 * max(1, pl["n4"]))
    if r["wt1"]:
        r["min_faults"] = 1
    elif r["wt2"]:
        r["min_faults"] = 2
    elif pl["n3"]:
        r["min_faults"] = 3
    elif pl["n4"] > 0.5:
        r["min_faults"] = 4
    else:
        r["min_faults"] = ">=5"
    r["peak_rss_MB"] = (round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                        if resource else None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in r.items() if k not in ("layers",)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
