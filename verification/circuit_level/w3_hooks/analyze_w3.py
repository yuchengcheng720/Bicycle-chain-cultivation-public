"""Mechanism classification and equivalence checks for the three-fault combinations of a trace_<cfg>.json
(produced by trace_w3.py).

Usage: python analyze_w3.py <trace.json> [<trace2.json> ...] [--out out]
Output: <out>/classes_<cfg>.json, cfg = the trace file stem minus the leading "trace_" (refuses to overwrite).

For each triple:
- each fault: gate (bc7:cxN), check type and position (i0, j0), data coordinate (beta, i, j), which term of
  the check that data is, and which CX layer it is on that ancilla;
- input equivalence: the "equivalent input error" (Z check: X on data d2 ⊗ Z on first-layer data d1;
  X check: Z on d2 ⊗ X on d1) is injected before bc7:cx1 on the noiseless circuit, and its detector set + obs
  are compared bit for bit with that fault's DEM signature;
- the triple's net equivalent input error: per-ring X set and Z set, whether each is a Steane weight-3
  codeword (a Fano line); the flipped rings;
- classification by normalization under the BC translation (i,j) -> (i+a, j+b) (both halves shifted together).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import stim

HERE = Path(__file__).resolve().parent          # verification/circuit_level/w3_hooks
ROOT = HERE.parents[2]                          # the repository root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from switching.core.codes import SCHED_X, SCHED_Z, BCCode, M7, embedding  # noqa: E402
from switching.routes.route2 import build_route2  # noqa: E402
from trace_w3 import NOISE  # noqa: E402

L = 5
C7 = BCCode(L, M7)
TERMS = C7.terms
COLS, _ = embedding(L)


def qid(b, i, j):
    return b * L * M7 + (i % L) * M7 + (j % M7)


def steane_words():
    g = C7.steane_generators()            # 3 x 7
    words = set()
    for m in range(1 << 3):
        v = np.zeros(7, np.uint8)
        for k in range(3):
            if (m >> k) & 1:
                v ^= g[k]
        words.add(tuple(int(x) for x in v))
    return words                           # the 8 Steane stabilizers (even codewords)


STAB = steane_words()


def classify_ring(js):
    """A 7-bit in-ring subset -> 'I' (stabilizer) / 'L' (logical: odd-Hamming codeword = stabilizer ⊕ all-ones)
    / 'E' (not in the Hamming code)."""
    v = tuple(1 if j in js else 0 for j in range(7))
    if v in STAB:
        return "I"
    if tuple(1 - x for x in v) in STAB:
        return "L"
    return "E"


def eff_input_error(kind, chk):
    """The equivalent input error of a single cx2 YY fault (in-code index -> Pauli)."""
    sched = SCHED_Z if kind == "za" else SCHED_X
    d1, d2 = TERMS[chk][sched[0]], TERMS[chk][sched[1]]
    if kind == "za":
        return {d2: "X", d1: "Z"}
    return {d2: "Z", d1: "X"}


def sim_input(circ, err, nq, inject_tick):
    sim = stim.FlipSimulator(batch_size=1, disable_stabilizer_randomization=True, num_qubits=nq)
    tick = 0
    for ins in circ:
        if ins.name == "TICK":
            tick += 1
            if tick == inject_tick:
                for q, P in err.items():
                    m = np.zeros((nq, 1), np.bool_)
                    m[q, 0] = True
                    sim.broadcast_pauli_errors(pauli=P, mask=m)
            continue
        if ins.name in NOISE:
            continue
        sim.do(ins)
    return (np.nonzero(sim.get_detector_flips()[:, 0])[0].tolist(),
            np.nonzero(sim.get_observable_flips()[:, 0])[0].tolist())


def main(paths, outdir: Path):
    summary = {}
    for path in paths:
        path = Path(path)
        name = path.stem
        r = json.loads(path.read_text())
        sw = build_route2(p=1e-3, p_init=0.0, l=L, rounds13=2, tree="ring", latency_steps=0, version="stim",
                          schedule=r["schedule"], rounds7=r["rounds7"], check=r["check"])
        circ = sw.circuit.flattened()
        labels = sw.params["step_labels"]
        tick_cx1 = 1 + labels.index("bc7:cx1")
        nq = circ.num_qubits
        layer = sw.detector_layer
        equiv_ok = 0
        nfault = 0
        rows = []
        for t in r["triples"]:
            faults = []
            net = defaultdict(lambda: {"X": set(), "Z": set()})
            fired_layers = []
            for s in t["sigs"]:
                si = r["sigs"][str(s)]
                Lc = si["locs"][0]
                (k0, c0), (k1, c1) = Lc["target_roles"]
                if k0 == "d":
                    kind, chk_ij, dco = k1, tuple(c1), tuple(c0)
                else:
                    kind, chk_ij, dco = k0, tuple(c0), tuple(c1)
                chk = chk_ij[0] * M7 + chk_ij[1]
                dq = qid(*dco)
                term = TERMS[chk].index(dq)
                sched = SCHED_Z if kind == "za" else SCHED_X
                lay = sched.index(term) + 1
                eff = eff_input_error(kind, chk)
                errp = {int(COLS[q]): P for q, P in eff.items()}
                det, obs = sim_input(circ, errp, nq, tick_cx1)
                ok = (det == si["dets"] and obs == si["obs"])
                equiv_ok += ok
                nfault += 1
                for q, P in eff.items():
                    b, rem = divmod(q, L * M7)
                    i, j = divmod(rem, M7)
                    net[(b, i)][P].add(j)
                fired_layers.append(dict(Counter(int(layer[d]) for d in si["dets"])))
                faults.append(dict(kind=kind, check=list(chk_ij), data=list(dco), term=term, cx_layer=lay,
                                   pauli=[p for _, p in Lc["pauli"]], eff_input=[[list(divmod(divmod(q, L * M7)[1], M7)),
                                   divmod(q, L * M7)[0], P] for q, P in eff.items()], equiv_input=ok))
            rings = {f"({b},{i})": {"X": sorted(v["X"]), "Z": sorted(v["Z"]), "X_cls": classify_ring(v["X"]),
                                     "Z_cls": classify_ring(v["Z"])} for (b, i), v in sorted(net.items())}
            # translation normalization: shift so the first fault's check has i0 = 0 and the j-set the minimal
            # translation
            kind = faults[0]["kind"]
            best = None
            for a in range(L):
                for bsh in range(M7):
                    key = tuple(sorted(((f["check"][0] + a) % L, (f["check"][1] + bsh) % M7) for f in faults))
                    if best is None or key < best:
                        best = key
            rows.append(dict(kind=kind, checks=[f["check"] for f in faults], canon=[list(x) for x in best],
                             js=sorted(f["check"][1] for f in faults), rings=rings, obs=t["sim_obs"],
                             fired_layers_per_fault=fired_layers, faults=faults, P=t["P"]))
        # classes: kind × the normalized shape
        cls = defaultdict(list)
        for x in rows:
            cls[(x["kind"], json.dumps(x["canon"]))].append(x)
        orbit = Counter((x["kind"]) for x in rows)
        jsets = Counter((x["kind"], tuple(x["js"])) for x in rows)
        out = dict(config=name, n3=len(rows), equiv_input_faults=f"{equiv_ok}/{nfault}",
                   by_kind=dict(orbit), n_canonical_classes=len(cls),
                   canonical_classes=[dict(kind=k[0], canon=json.loads(k[1]), n=len(v), rep=v[0]) for k, v in cls.items()],
                   j_sets=[dict(kind=k[0], js=list(k[1]), n=v) for k, v in sorted(jsets.items())],
                   all_rings_logical=all(all((rv["X_cls"] in ("L",) or not rv["X"]) and (rv["Z_cls"] in ("L",) or not rv["Z"])
                                             for rv in x["rings"].values()) for x in rows),
                   n_rings_flipped=dict(Counter(len(x["obs"]) for x in rows)),
                   rings_pattern=dict(Counter(" ".join(f"{k}:{'X' if v['X'] else ''}{'Z' if v['Z'] else ''}"
                                                       for k, v in x["rings"].items()) for x in rows)),
                   rows=rows)
        dst = outdir / f"classes_{name.replace('trace_', '')}.json"
        if dst.exists():
            print(f"{dst} already exists, refusing to overwrite"); sys.exit(2)
        outdir.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        summary[name] = {k: out[k] for k in ("n3", "equiv_input_faults", "by_kind", "n_canonical_classes", "j_sets",
                                             "all_rings_logical", "n_rings_flipped", "rings_pattern")}
        print(name, json.dumps(summary[name], ensure_ascii=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", help="trace_w3.py output json files")
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    main(a.traces, Path(a.out))
