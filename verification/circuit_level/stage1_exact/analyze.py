"""Classification of the weight-3 hit class triples by class representative: segment
(A before the injection T_DAG / B up to the check's T_DAG layer / C inside the check T_DAG -> T /
D from the check's T layer on), whether a flag qubit is touched, and the (acc, err) type
(1,1 = undetected direct logical error; <1 = involves the true-T projection).

    python analyze.py [TAG:FLAGQ,FLAGQ ...]    (default: double_gen / zflag_gen / zflag_compact)

Reads out/<tag>.json and out/circ/<tag>_T.magna next to this script; prints the grouped masses.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import magna

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "magna_accel"))

DEFAULT = (("zflag_compact", {15, 16}),)
for tag, flags in ([(t, set(int(q) for q in f.split(",")) if f else set()) for t, f in
                    (a.split(":", 1) for a in sys.argv[1:])] or DEFAULT):
    R = json.load(open(HERE / "out" / f"{tag}.json")); pn = R["summary"]["p_none"]; keep = R["summary"]["keep_to_w3"]
    ins = magna.load_circuit(str(HERE / "out" / "circ" / f"{tag}_T.magna")).instructions
    tl = [k for k, x in enumerate(ins) if x.name in ("T", "T_DAG")]
    inj = tl[0]; multi = [k for k in tl if len(ins[k].targets) > 1]
    c0, c1 = multi[0], multi[1]
    rec2op = {}
    for k, x in enumerate(ins):
        for r in (x.records or ()):
            rec2op[getattr(r, "index", r)] = k
    def info(d):
        if d.startswith("flip"):
            r = int(d[4:].split(":")[0].strip("[]rec")) if d[4:].strip("[]").isdigit() else None
            k = rec2op.get(r, -1) if r is not None else -1
            q = {t.index for t in ins[k].targets} if k >= 0 else set()
            return ("A" if k < inj else "B" if k < c0 else "C" if k < c1 else "D") + "m", bool(q & flags)
        op = int(d.split(":")[0][2:]); qs = {int(t[1:]) for t in d.split(":")[1].split("*")}
        return ("A" if op < inj else "B" if op < c0 else "C" if op < c1 else "D"), bool(qs & flags)
    cat = defaultdict(lambda: [0, 0.0]); typ = defaultdict(lambda: [0, 0.0]); fl = defaultdict(lambda: [0, 0.0])
    ex = {}
    for h in R["w3_hits"]:
        m = pn * h["w"] * h["err"] / keep
        inf = [info(d) for d in h["rep_desc"]]
        key = "".join(sorted(x[0] for x in inf)); nf = sum(x[1] for x in inf)
        t = "acc=err=1" if h["acc"] == 1 and h["err"] == 1 else f"acc={h['acc']:.3g},err={h['err']:.3g}"
        for D, k in ((cat, key), (typ, t), (fl, f"flag_faults={nf}")):
            D[k][0] += h["n"]; D[k][1] += m
        ex.setdefault(key, h["rep_desc"])
    print(f"== {tag}  T lines(op) inj={inj} check T_DAG={c0} T={c1}; dF_w3={sum(v[1] for v in typ.values()):.3e}")
    for D in (typ, fl, cat):
        for k, v in sorted(D.items(), key=lambda kv: -kv[1][1])[:8]:
            print(f"  {k:28s} n={v[0]:7d} delta={v[1]:.3e}  {ex.get(k, '')}")
    print("  first flip desc example:", next((d for h in R["w3_hits"] for d in h["rep_desc"] if d.startswith("flip")), None))
