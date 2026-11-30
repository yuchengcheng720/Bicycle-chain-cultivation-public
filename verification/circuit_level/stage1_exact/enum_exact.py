"""Exact weight-1 / weight-2 enumeration on the true-T (or S-surrogate) circuit text: every fault
location x every Pauli alternative, singles and all unordered pairs, each judged exactly by magna.

    python -I enum_exact.py --circ X_T.txt --meta X.meta.json --workdir <W> --out res.json [--a0 KEEP]

- Circuit: the exact-T text produced by gen_variants.py (or the S-surrogate .stim), converted to
  .magna by magna_accel.to_magna with all detectors postselected; magna's DETECTOR is the raw parity,
  which is 0 at p=0 for these circuits (verified at generation time: noiseless keep = 1), so direct
  postselection is valid.
- Single fault i (the k-th alternative of noise category c, probability p_i): acc_i, err_i = the
  exact "accepted" and "accepted-and-logically-wrong" probabilities.
- Weight 2: all unordered pairs {i, j} with i, j from different noise categories (same category is
  exclusive); err_ij > 0 records a malignant pair (conditioned on no other fault occurring).
- delta(1-F)_w2 = sum_{ij} p_i p_j err_ij * prod_{c not in {ci,cj}}(1-P_c) / A, with A = --a0
  (e.g. a sampled keep rate) or the first-order acceptance estimate.
- Malignant pairs are grouped into configurations by "the Pauli each fault leaves on the qubits when
  propagated through the Cliffords up to the post-check T layer" (compare Chan et al fig. 7).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "magna_accel"))
from to_magna import convert  # noqa: E402  (from magna_accel)

import magna  # noqa: E402
from magna.file_api import NoiseDraw  # noqa: E402

OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12, "max_terms": 4096}


def propagate(ops, op, paulis, stop_at):
    """Propagate the Pauli ({q: 'X'|'Y'|'Z'}) from just after line op through CX/resets up to stop_at."""
    x = {q for q, k in paulis if k in "XY"}
    z = {q for q, k in paulis if k in "ZY"}
    for j in range(op + 1, stop_at):
        h, _, body = ops[j].partition(" ")
        h = h.split("(")[0]
        t = body.split()
        if h == "CX" and not any(s.startswith("rec[") for s in t):
            for a, b in zip(map(int, t[0::2]), map(int, t[1::2])):
                if a in x:
                    x ^= {b}
                if b in z:
                    z ^= {a}
        elif h in ("R", "RX", "RY", "MR", "MRX"):
            for q in map(int, t):
                x.discard(q)
                z.discard(q)
    out = []
    for q in sorted(x | z):
        out.append(("Y" if q in x and q in z else "X" if q in x else "Z") + str(q))
    return "*".join(out) or "I"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--circ", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a0", type=float, default=None)
    ap.add_argument("--max-weight", type=int, default=2, choices=[1, 2])
    a = ap.parse_args()
    meta = json.loads(Path(a.meta).read_text())
    text = Path(a.circ).read_text()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists, refusing to overwrite")
    mpath = Path(a.workdir) / (Path(a.out).stem + ".magna")
    if mpath.exists():
        raise SystemExit(f"{mpath} already exists, refusing to overwrite")
    mpath.write_text(convert(text, list(range(meta["num_detectors"]))))
    t0 = time.time()
    comp = magna.compile_circuit(magna.load_circuit(str(mpath)),
                                 task={"schema_version": 1, "error_observables": list(range(meta["num_observables"]))},
                                 options=OPTS)
    ns = comp.noise_schedule
    ops = [x.strip() for x in mpath.read_text().splitlines() if x.strip()]
    # The post-check T layer: the last "T multi-qubit" line (true-T text) or S line (S surrogate)
    # with no CX after it -- the propagation endpoint for the configuration grouping.
    tq = "S" if a.circ.endswith(".stim") else "T"
    # The post-check T layers (one line per check; excludes the T inside the trailing MPP sandwich,
    # which directly follows an MPP line)
    t_lines = [i for i, x in enumerate(ops) if x.split(" ")[0] == tq and len(x.split()) > 2
               and not ops[i - 1].startswith("MPP")]
    data_q = sorted(map(int, ops[t_lines[-1]].split()[1:])) if t_lines else []
    last_mpp = [x for x in ops if x.startswith("MPP ")][-1].split()[1:]
    x_stabs = [frozenset(int(u[1:]) for u in g.split("*")) for g in last_mpp if all(u[0] == "X" for u in g.split("*"))]
    stop = t_lines[-1] if t_lines else len(ops)

    def canon_x(sup):
        """Reduce an X support on the data qubits by the X stabilizers to the minimal-weight rep."""
        best = None
        for m in range(1 << len(x_stabs)):
            s = set(sup)
            for b, st in enumerate(x_stabs):
                if m >> b & 1:
                    s ^= st
            key = (len(s), sorted(s))
            if best is None or key < best:
                best = key
        return best[1]
    singles, probs = [], []
    for c, (pc, ac) in enumerate(zip(ns.probabilities, ns.actions)):
        for k, (pk, (oid, g)) in enumerate(zip(pc, ac)):
            if oid == "report":
                singles.append(dict(c=c, k=k, op=-1, report=g, desc=f"flip{g}"))
            else:
                singles.append(dict(c=c, k=k, op=int(oid[2:]), oid=oid, g=tuple(g),
                                    desc=f"{oid}:" + "*".join(x["kind"] + str(x["qubits"][0]) for x in g)))
            probs.append(float(Fraction(*pk)))
    probs = np.array(probs)
    ncat = len(ns.probabilities)
    pcat = np.zeros(ncat)
    cat = np.array([s["c"] for s in singles])
    np.add.at(pcat, cat, probs)
    p_none = float(np.prod(1 - pcat))
    prng = random.Random(1)

    def evaluate(idx):
        gates, flips = {}, []
        for i in idx:
            s = singles[i]
            if s["op"] < 0:
                flips.append(s["report"])
            else:
                gates[s["oid"]] = gates.get(s["oid"], ()) + s["g"]
        r = comp.sample(prng, noise=NoiseDraw(gates=gates, report_flips=tuple(flips)))
        return float(r["acceptance"]), float(r["error"])

    n = len(singles)
    acc1 = np.zeros(n)
    err1 = np.zeros(n)
    for i in range(n):
        acc1[i], err1[i] = evaluate([i])
    t1 = time.time()
    a0_first = p_none * (1 + float(np.sum(probs / (1 - pcat[cat]) * acc1)))
    A = a.a0 if a.a0 is not None else a0_first
    w1_hits = [dict(f=singles[i]["desc"], p=probs[i], acc=acc1[i], err=err1[i]) for i in range(n) if err1[i] > 0]
    w1_mass = float(np.sum(probs[err1 > 0] / (1 - pcat[cat[err1 > 0]]) * err1[err1 > 0])) * p_none
    hits = []
    w2 = 0.0
    npairs = 0
    if a.max_weight >= 2:
        for i in range(n):
            ci = singles[i]["c"]
            for j in range(i + 1, n):
                if singles[j]["c"] == ci:
                    continue
                npairs += 1
                acc, err = evaluate([i, j])
                if err > 0:
                    cj = singles[j]["c"]
                    w = probs[i] * probs[j] * err * p_none / ((1 - pcat[ci]) * (1 - pcat[cj]))
                    w2 += w
                    hits.append((i, j, acc, err, w))
    t2 = time.time()

    def prop(i):
        """The Pauli the fault leaves at the first post-check T layer after it ("after:" if none)."""
        s = singles[i]
        if s["op"] < 0:
            return s["desc"]
        nxt = [L for L in t_lines if L > s["op"]]
        if not nxt:
            return "after:" + s["desc"]
        return f"T@{nxt[0]}:" + propagate(ops, s["op"], [(x["qubits"][0], x["kind"]) for x in s["g"]], nxt[0])

    def xdata(pstr):
        if ":" not in pstr or pstr.startswith(("flip", "after")):
            return set()
        body = pstr.split(":", 1)[1]
        return {int(u[1:]) for u in body.split("*") if u[0] in "XY" and int(u[1:]) in data_q} if body != "I" else set()

    groups = defaultdict(lambda: dict(n=0, weight=0.0, acc=set(), err=set(), example=None))
    coarse = defaultdict(lambda: dict(n=0, weight=0.0, keys=set()))
    for i, j, acc, err, w in hits:
        pi, pj = prop(i), prop(j)
        key = " + ".join(sorted([pi, pj]))
        ck = "X" + ",".join(map(str, canon_x(xdata(pi) ^ xdata(pj))))
        coarse[ck]["n"] += 1
        coarse[ck]["weight"] += w
        coarse[ck]["keys"].add(key)
        g = groups[key]
        g["n"] += 1
        g["weight"] += w
        g["acc"].add(acc)
        g["err"].add(err)
        if g["example"] is None:
            g["example"] = [singles[i]["desc"], singles[j]["desc"]]
    groups_out = sorted(({"propagated_to_T_layer": k, "n_pairs": v["n"], "weight": v["weight"],
                          "acceptance": sorted(v["acc"]), "accept_and_wrong": sorted(v["err"]), "example": v["example"]}
                         for k, v in groups.items()), key=lambda d: -d["weight"])
    out = dict(circ=a.circ, tag=meta["tag"], check=meta.get("check"), circ_md5=meta.get("T_md5") if tq == "T" else meta.get("S_md5"),
               mode=tq, n_ops=len(ops), stop_line=stop, n_noise_channels=ncat, n_singles=n, p_none=p_none,
               a0_first_order=a0_first, a0_used=A,
               w1_n_malignant=len(w1_hits), w1_accept_wrong_mass=w1_mass, w1_delta_1mF=w1_mass / A, w1_hits=w1_hits[:200],
               n_pairs=npairs, w2_n_malignant=len(hits), w2_accept_wrong_mass=w2, w2_delta_1mF=w2 / A,
               data_qubits=data_q, check_T_lines=t_lines,
               w2_n_configurations=len(groups_out), w2_configurations=groups_out,
               w2_classes_by_data_X=sorted(({"data_X_mod_stabilizers": k, "n_pairs": v["n"], "weight": v["weight"],
                                             "n_configurations": len(v["keys"])} for k, v in coarse.items()),
                                           key=lambda d: -d["weight"]),
               w2_hits=[dict(f1=singles[i]["desc"], f2=singles[j]["desc"], acceptance=acc, accept_and_wrong=err, weight=w)
                        for i, j, acc, err, w in sorted(hits, key=lambda h: -h[4])[:400]],
               seconds=dict(compile_singles=round(t1 - t0, 1), pairs=round(t2 - t1, 1)))
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("w1_hits", "w2_hits", "w2_configurations", "w2_classes_by_data_X")}, default=str))
    for g in out["w2_classes_by_data_X"]:
        print(" class", g)
    for g in groups_out[:12]:
        print("  ", g["n_pairs"], f"{g['weight']:.3e}", g["acceptance"], g["accept_and_wrong"], g["propagated_to_T_layer"], g["example"])


if __name__ == "__main__":
    main()
