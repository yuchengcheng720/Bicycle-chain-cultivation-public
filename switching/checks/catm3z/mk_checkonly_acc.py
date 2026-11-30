# Builds a "noise on the check segment only" .magna, attributing noise by operation; driven as a
# subprocess by catm3z_verify.py. Output json keys and judgment logic unchanged.
"""Flag set = the "check auxiliaries", meta roles zflag and acc* (so accumulator noise on head-slot RX /
tail-slot steps also counts).
A label-only variant of this filter (check:* steps keep all their noise, all other steps stripped
entirely) misses flag-gate noise that was moved into the BC7 measurement step (head slot), the BC7
layer-8 CX step or the BC13 round-1 reset step (tail slot). This version:
  - steps whose label starts with check: keep every noise line (as the label-only variant);
  - all other steps: keep only noise targets acting on flag qubits (DEPOLARIZE1/X_ERROR/Z_ERROR
    flag targets; DEPOLARIZE2 pairs containing a flag, i.e. post-gate noise of a CX(data->flag)),
    drop the rest. Flag qubits = meta roles "zflag" and acc*.
Differs from the label-only variant only in flag noise outside check steps (in this
schedule: head-slot X_ERROR after the flag R, tail-slot X_ERROR before the flag M). T / partner RX
in the head slot and T_DAG / partner MX in the tail slot still do not count (same convention).
Usage: mk_checkonly_acc.py <in.base.magna> <meta.json> <out.base.magna> [--report <json>]
(refuses to overwrite out)"""
import json
import sys
from pathlib import Path

src, meta, dst = map(Path, sys.argv[1:4])
rep = Path(sys.argv[sys.argv.index("--report") + 1]) if "--report" in sys.argv else None
assert not dst.exists(), dst
m = json.loads(meta.read_text())
lab, off = m["step_labels"], m["tick_offset"]
flags = {int(q) for q, r in m["roles"].items() if r == "zflag" or r.startswith("acc")}
NOISE1 = ("DEPOLARIZE1", "X_ERROR", "Z_ERROR")
out, t = [], 0
kept_full = kept_flag = drop = 0
by_step = {}
for s in src.read_text().splitlines():
    w = s.strip()
    if w == "TICK":
        t += 1
    head = w.split("(")[0].split(" ")[0]
    if head in NOISE1 + ("DEPOLARIZE2",):
        k = t - off
        name = lab[k] if 0 <= k < len(lab) else ("input" if k < 0 else "tail")
        if name.startswith("check:"):
            kept_full += 1
            out.append(s)
            continue
        gate, tg = w.split(" ", 1)[0], [int(x) for x in w.split()[1:]]
        if head == "DEPOLARIZE2":
            keep = [p for p in zip(tg[0::2], tg[1::2]) if flags & set(p)]
            keep = [q for p in keep for q in p]
        else:
            keep = [q for q in tg if q in flags]
        if keep:
            kept_flag += 1
            by_step[name] = by_step.get(name, 0) + (len(keep) // 2 if head == "DEPOLARIZE2" else len(keep))
            out.append(gate + " " + " ".join(map(str, keep)))
        else:
            drop += 1
        continue
    out.append(s)
dst.write_text("\n".join(out) + "\n")
msg = dict(src=str(src), dst=str(dst), kept_check_lines=kept_full, kept_flag_partial_lines=kept_flag,
           dropped_lines=drop, flag_noise_targets_outside_check_steps=by_step, n_flags=len(flags))
print(json.dumps(msg, ensure_ascii=False))
if rep:
    assert not rep.exists(), rep
    rep.write_text(json.dumps(msg, indent=1, ensure_ascii=False))
