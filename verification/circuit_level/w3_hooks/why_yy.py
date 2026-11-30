"""Why only YY: for the 15 two-qubit Pauli faults on one CX(data d2 -> Z ancilla c) (and the X-ancilla
version) of the BC7 round's cx2 layer, decide whether the fault is "input-equivalent" (its DEM signature
equals that of some input error acting only on d1 and d2), and if so what the equivalent input error is.

Usage: python why_yy.py [--out out]  ->  <out>/why_yy.json (refuses to overwrite)
"""
import argparse
import itertools
import json
import sys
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
C7 = BCCode(L, M7); COLS, _ = embedding(L)
# check="single" is passed explicitly: this analysis uses the single double-check circuit, while the
# switching module's default check is "catm3z" (which carries its own schedule).
sw = build_route2(p=1e-3, p_init=0.0, l=L, rounds13=2, tree="ring", latency_steps=0, version="stim",
                  schedule="pipe", check="single")
circ = sw.circuit.flattened(); labels = sw.params["step_labels"]; nq = circ.num_qubits
n13 = 26 * L; k13 = 13 * L
t_cx1, t_cx3 = 1 + labels.index("bc7:cx1"), 1 + labels.index("bc7:cx3")


def run(inj_tick, err):
    sim = stim.FlipSimulator(batch_size=1, disable_stabilizer_randomization=True, num_qubits=nq)
    tick = 0
    for ins in circ:
        if ins.name == "TICK":
            tick += 1
            if tick == inj_tick:
                for q, P in err.items():
                    m = np.zeros((nq, 1), np.bool_); m[q, 0] = True
                    sim.broadcast_pauli_errors(pauli=P, mask=m)
            continue
        if ins.name in NOISE:
            continue
        sim.do(ins)
    return (tuple(np.nonzero(sim.get_detector_flips()[:, 0])[0]), tuple(np.nonzero(sim.get_observable_flips()[:, 0])[0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    out = {}
    for kind, sched, anc0 in (("za", SCHED_Z, n13 + k13), ("xa", SCHED_X, n13)):
        c = 0
        d1, d2 = C7.terms[c][sched[0]], C7.terms[c][sched[1]]
        p1, p2, pa = int(COLS[d1]), int(COLS[d2]), anc0 + c
        # the input-error dictionary: 16 combinations on d1, d2
        inp = {}
        for P1, P2 in itertools.product("IXYZ", repeat=2):
            e = {q: P for q, P in ((p1, P1), (p2, P2)) if P != "I"}
            inp[run(t_cx1, e)] = f"d1:{P1} d2:{P2}"
        res = {}
        for Pd, Pa in itertools.product("IXYZ", repeat=2):
            if Pd == Pa == "I":
                continue
            e = {q: P for q, P in ((p2, Pd), (pa, Pa)) if P != "I"}
            sig = run(t_cx3, e)           # injecting at the start of the cx3 step = after the cx2 gate
            res[f"data:{Pd} anc:{Pa}"] = dict(equiv_input=inp.get(sig), n_det=len(sig[0]), obs=list(map(int, sig[1])))
        out[kind] = dict(check=0, d1=[int(x) for x in divmod(d1, L * M7)], d2=[int(x) for x in divmod(d2, L * M7)],
                         faults=res)
        print(kind, json.dumps(res, ensure_ascii=False))
    for kind in out:
        eq = sorted(k for k, v in out[kind]["faults"].items() if v["equiv_input"])
        print(kind, "input-equivalent faults:", eq, f"({len(eq)}/15)")
    outdir = Path(a.out)
    dst = outdir / "why_yy.json"
    if dst.exists():
        print(f"{dst} already exists, refusing to overwrite"); return 2
    outdir.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote why_yy.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
