# Protocol-level proof for the CATM-family check segment (Clifford part, exact via stim tableau,
# p-independent); the schedule table comes from routes.route2.catm3z_context, the same CatPlan the
# circuit is generated from.
"""Protocol-level proof for the CATM family (Clifford segment, exact via stim tableau), p-independent.

The check segment between T and T_DAG is a pure CNOT network + resets + measurements (cat-qubit
operations inside BC7 / BC13 round 1 touch only cat qubits and commute with the BC rounds' data
operations, so the segment can be strung together by absolute step t). This script takes that
segment from the catm3z_context schedule table (the same table the circuit is generated from) and
checks:
  A. ordering: every cat qubit is reset exactly once (its first operation) and measured exactly
     once (its last operation); data qubits only appear as CX targets inside the segment.
  B. tableau, branch by branch: random Clifford states of 70 data qubits + 70 reference qubits
     (four kinds: data-only random, data entangled with reference, Choi states, X_all eigenstates)
     run through the segment, checking (i) all MZ detectors = 0 and all tree roots read equal
     (error-free: A = B = ...); (ii) the final state (cat qubits reset after being measured) has
     exactly the canonical stabilizers of "the same input directly postselected onto
     X_all = (-1)^readout" -- i.e. this segment is exactly a projective measurement of X_all,
     requiring no classical correction (no X frame) and leaking no other data information.
  C. GF(2) back-substitution: every measured Heisenberg operator pushed back to the segment start
     must be I or X_all on the data part (MX roots), I (MZ), with the cat part inside the span of
     the initial-state stabilizers (RX -> X, R -> Z) <=> the outcome is deterministic.

    python -I -B switching/checks/catm3z/proof.py --out <json> [--n-random 200 --seed 20261021]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import stim

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

SW = Path(__file__).resolve().parents[2]                 # switching/
if str(SW) not in sys.path:
    sys.path.insert(0, str(SW))
from routes.route2 import catm3z_context  # noqa: E402


def plan_dict(ctx: dict) -> dict:
    """CatPlan -> the dict shape used here: ops, cat, ntrees, dets = [(layer, type, index, record-key
    list)] (same keys as emit_cat_detectors)."""
    pl = ctx["plan"]
    X = sorted(pl.roots)
    dets = [(2, "X", 0, [f"root{X[0]}"])] + [(2, "X", i, [f"root{X[i]}", f"root{X[i - 1]}"]) for i in range(1, len(X))]
    dets += [(2, "Z", len(X) + j, [k]) for j, k in enumerate(pl.mz_keys)]
    return dict(ops=pl.ops, cat=set(pl.cat), ntrees=len(X), dets=dets)


def prove(n_random: int = 200, seed: int = 20261021, design: str = "CATM3_Z") -> dict:
    class a:  # noqa: N801 -- keeps the a.seed / a.n_random / a.design attribute spelling
        pass
    a.n_random, a.seed, a.design = n_random, seed, design
    ctx = catm3z_context(5)
    pl = plan_dict(ctx)
    data = [int(x) for x in ctx["lay7"].data]
    cat = sorted(pl["cat"])
    ts = sorted(pl["ops"])
    # ---------------------------------------------------------------- A ordering
    seq = {q: [] for q in cat}
    viol = []
    for t in ts:
        for kind, items in pl["ops"][t].items():
            for x in items:
                if kind == "CX":
                    c, tg = x
                    if tg in set(data) and c not in pl["cat"]:
                        viol.append(("data CX control is not a cat state", t, x))
                    if c in set(data):
                        viol.append(("data qubit used as control", t, x))
                    for q in x:
                        if q in seq:
                            seq[q].append((t, "CX"))
                elif kind in ("MX", "MZ"):
                    if x[1] in seq:
                        seq[x[1]].append((t, kind))
                elif kind in ("RX", "R"):
                    if x in seq:
                        seq[x].append((t, kind))
    for q, s in seq.items():
        kinds = [k for _, k in s]
        if kinds[0] not in ("RX", "R") or kinds.count("RX") + kinds.count("R") != 1:
            viol.append(("reset order", q, kinds))
        if kinds[-1] not in ("MX", "MZ") or kinds.count("MX") + kinds.count("MZ") != 1:
            viol.append(("measurement order", q, kinds))
    # segment (CX / resets / measurements only; T, T_DAG are outside the segment)
    segment = []
    for t in ts:
        o = pl["ops"][t]
        segment.append((t, o.get("RX", []), o.get("R", []), o.get("CX", []), o.get("MX", []), o.get("MZ", [])))
    dkeys = [ks for _, _, _, ks in pl["dets"]]
    roots = [k for k in dkeys[0]] + [k[0] for k in dkeys[1:pl["ntrees"]]]
    # ---------------------------------------------------------------- C GF(2) back-substitution
    idx = {q: i for i, q in enumerate(data + cat)}
    N = len(idx)
    nd = len(data)


    def back(op_x: np.ndarray, op_z: np.ndarray, t_meas: int):
        """Push the Pauli (x, z GF(2) vectors) of step t_meas (measurement time) back to the segment
        start. CX(c->t) conjugation: X_c -> X_cX_t, Z_t -> Z_cZ_t (self-inverse), so the
        back-propagation does x_t ^= x_c, z_c ^= z_t."""
        x, z = op_x.copy(), op_z.copy()
        for t, _, _, cxs, _, _ in reversed(segment):
            if t >= t_meas:
                continue
            for c, tg in cxs:
                ci, ti = idx[c], idx[tg]
                x[ti] ^= x[ci]
                z[ci] ^= z[ti]
        return x, z


    init = {}
    for t, rx, r, _, _, _ in segment:
        for q in rx:
            init[q] = "X"
        for q in r:
            init[q] = "Z"
    meas = {}
    for t, _, _, _, mx, mz in segment:
        for k, q in mx:
            meas[k] = (t, q, "X")
        for k, q in mz:
            meas[k] = (t, q, "Z")
    gf = {}
    bad_gf = []
    for k, (t, q, b) in meas.items():
        x, z = np.zeros(N, np.uint8), np.zeros(N, np.uint8)
        (x if b == "X" else z)[idx[q]] = 1
        x, z = back(x, z, t)
        dx, dz = x[:nd], z[:nd]
        cx_, cz_ = x[nd:], z[nd:]
        det_cat = all((not cx_[i] or init[c] == "X") and (not cz_[i] or init[c] == "Z") for i, c in enumerate(cat))
        gf[k] = (int(dx.sum()), int(dz.sum()), det_cat, b)
        if b == "Z" and not (dx.sum() == 0 and dz.sum() == 0 and det_cat):
            bad_gf.append((k, gf[k]))
        if b == "X" and not (dz.sum() == 0 and dx.sum() in (0, nd) and det_cat):
            bad_gf.append((k, gf[k]))
    root_x = {k: gf[k][0] for k in roots}
    # ---------------------------------------------------------------- B tableau
    rng = random.Random(a.seed)
    nref = nd
    REF0 = max(idx) + 1                 # reference qubit numbering starts after the cat qubits
    refs = list(range(REF0, REF0 + nref))
    allq = data + refs
    XALL = stim.PauliString("".join("X" if q in set(data) else "_" for q in range(REF0 + nref)))


    def prep(kind, sim):
        nq = REF0 + nref
        if kind == "data":
            t = stim.Tableau.random(nd)
            sim.do_tableau(t, data)
        elif kind == "ent":
            t = stim.Tableau.random(nd + nref)
            sim.do_tableau(t, allq)
        elif kind == "choi":
            for d, r in zip(data, refs):
                sim.h(r)
                sim.cnot(r, d)
            t = stim.Tableau.random(nd)
            sim.do_tableau(t, data)
        elif kind == "xall":
            t = stim.Tableau.random(nd + nref)
            sim.do_tableau(t, allq)
            sim.postselect_observable(XALL, desired_value=bool(rng.getrandbits(1)))
        sim.set_num_qubits(nq)


    n_ok = n_fail = 0
    fails = []
    for it in range(a.n_random):
        kind = ["data", "ent", "choi", "xall"][it % 4]
        seed = rng.getrandbits(32)
        s1 = stim.TableauSimulator(seed=seed)
        prep(kind, s1)
        s2 = s1.copy()
        rec = {}
        for t, rx, r, cxs, mx, mz in segment:
            for q in rx:
                s1.reset_x(q)
            for q in r:
                s1.reset_z(q)
            for c, tg in cxs:
                s1.cnot(c, tg)
            for k_, q in mx:
                s1.h(q)                  # MX = MZ after H (qubit unused afterwards, reset at segment end)
                rec[k_] = s1.measure(q)
            for k_, q in mz:
                rec[k_] = s1.measure(q)
        for q in cat:
            s1.reset_z(q)
        dvals = [int(sum(rec[k] for k in ks) % 2) for ks in dkeys]
        rA = int(rec[dkeys[0][0]])
        ok = all(v == 0 for v in dvals[1:]) and dvals[0] == rA
        s2.postselect_observable(XALL, desired_value=bool(rA))
        same = s1.canonical_stabilizers() == s2.canonical_stabilizers()
        if ok and same:
            n_ok += 1
        else:
            n_fail += 1
            fails.append(dict(it=it, kind=kind, dets_nonzero=[i for i, v in enumerate(dvals) if v and i > 0], same=same))
    res = dict(design=a.design, script=str(Path(__file__).resolve()), script_md5=hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
               double_check_md5=hashlib.md5((SW / "core" / "double_check.py").read_bytes()).hexdigest(), seed=a.seed, n_random=a.n_random,
               n_cat=len(cat), n_meas=len(meas), n_dets=len(dkeys), segment_t=[ts[0], ts[-1]],
               A_order_violations=viol[:20], n_order_violations=len(viol),
               C_gf2_bad=bad_gf[:20], n_gf2_bad=len(bad_gf), root_data_X_weight=root_x,
               B_tableau=dict(ok=n_ok, fail=n_fail, fails=fails[:10]),
               pass_=not viol and not bad_gf and n_fail == 0 and all(v == nd for v in root_x.values()),
               peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261021)
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), out
    res = prove(a.n_random, a.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("root_data_X_weight",)}, ensure_ascii=False, default=str)[:2000])


if __name__ == "__main__":
    main()
