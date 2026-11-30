"""Summarize enum_exact.py outputs: per-variant weight-1 / weight-2 malignant counts,
delta(1-F)_w2, and the malignant pairs of the double check grouped by X hook (the four
configurations of Chan et al fig. 7).

    python -I summarize.py out/enum_*.json

For each hook the printed dF column is the hook's accept-and-wrong mass divided by a0_used of the
json (with --a0 given at enumeration time this is the sampled keep rate; the mass column is raw).
"""
import json
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    d = json.load(open(path))
    print(f"{d['tag']:16s} {d['mode']}  singles={d['n_singles']:5d} pairs={d['n_pairs']:9d}  w1_mal={d['w1_n_malignant']}  "
          f"w2_mal={d['w2_n_malignant']}  w2_mass={d['w2_accept_wrong_mass']:.3e}  dF_w2={d['w2_delta_1mF']:.3e}  A0={d['a0_used']:.4f}")
    hooks = defaultdict(lambda: [0, 0.0, set()])
    for g in d["w2_configurations"]:
        parts = g["propagated_to_T_layer"].split(" + ")
        def xw(p):
            if not p.startswith("T@"):
                return 0
            body = p.split(":", 1)[1]
            return sum(u[0] in "XY" for u in body.split("*")) if body != "I" else 0
        hook = max(parts, key=xw)
        other = [p for p in parts if p is not hook] or [hook]
        h = hooks[hook]
        h[0] += g["n_pairs"]
        h[1] += g["weight"]
        h[2].add(other[0])
    for k, (n, w, oth) in sorted(hooks.items(), key=lambda kv: -kv[1][1]):
        print(f"    hook {k:40s} pairs={n:3d}  weight={w:.3e}  dF={w / d['a0_used']:.3e}  partners={sorted(oth)}")
