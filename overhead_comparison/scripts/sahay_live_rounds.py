"""Per-segment live-qubit count for a stim circuit (Sahay et al. MSC_foldedH sample circuits).

Usage: python -I sahay_live_rounds.py <circuit.stim> [shots] [seed] [grouping] [retention] [chunk]
  grouping: rounds as 1-based segment groups, e.g. "1|2|3|4|5|6|7+8|9+10|11|12|13"; segments not
  listed are dropped (noiseless final round).  With shots>0 prints Vbar = sum_round |union live| * phi(first seg)
  and V_T = Vbar / retention.
  chunk: shots per sampler call (default 500000).  The sampled survival depends on the chunk
  size as well as the seed, so the same seed with a different chunk gives a different sample.

Segments: the circuit is cut after every measurement instruction (M, MX, MY, MR, MRX, MRY, MPP);
consecutive measurement instructions with no gate between them are merged into one segment.
Identity "I" instructions (idle markers) are ignored.
Live rule (our convention): a qubit becomes live in the segment where it is first used (gate or
measurement) after a reset; it stays live (also while idle) until measured; MR/MRX = measure+reset
(not live again until next used).  Noise instructions are not "use".
For every segment prints: index, measurement summary, #live, #touched, #reset-in-seg-and-used,
#idle-but-live (live but not touched), #noise instructions, whether gates are noisy, and the
fraction of shots reaching the segment start under hard postselection (detectors with no 4th
coordinate or coord[3]==1), sampled in chunks of `chunk` shots (the last chunk may be smaller).
"""
import sys
import numpy as np
import stim

MEAS = {"M", "MX", "MY", "MR", "MRX", "MRY", "MPP", "MZ"}
MEAS_RESET = {"MR", "MRX", "MRY"}
RESET = {"R", "RX", "RY", "RZ"}
SKIP = {"I", "TICK", "QUBIT_COORDS", "SHIFT_COORDS", "OBSERVABLE_INCLUDE", "DETECTOR"}


def is_noise(name):
    return name.startswith(("DEPOLARIZE", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL", "E", "ELSE"))


def analyse(c):
    state = {}  # q -> 'off' | 'pending' | 'live'
    segs = []
    cur = dict(live=set(), touched=set(), newlive=set(), noise=0, gates=0, meas=[], noisy_meas=False,
               start_live=None)
    cur["start_live"] = set()
    det_seg, ps = [], []
    last_was_meas = False
    seg_idx = 0

    def close():
        nonlocal cur, seg_idx
        segs.append(cur)
        seg_idx += 1
        sl = {q for q, s in state.items() if s == "live"}
        cur = dict(live=set(sl), touched=set(), newlive=set(), noise=0, gates=0, meas=[], noisy_meas=False,
                   start_live=sl)

    for inst in c:
        n = inst.name
        if n == "DETECTOR":
            a = inst.gate_args_copy()
            det_seg.append(seg_idx)  # 0-based index of the segment whose measurement precedes it
            ps.append(len(a) < 4 or a[3] == 1.0)
            continue
        if n in SKIP:
            continue
        qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if is_noise(n):
            cur["noise"] += 1
            continue
        if n in MEAS:
            if not last_was_meas and cur["meas"] and False:
                pass
            for q in qs:
                if state.get(q, "off") != "live":
                    cur["newlive"].add(q)
                cur["live"].add(q)
                cur["touched"].add(q)
                state[q] = "pending" if n in MEAS_RESET else "off"
            cur["meas"].append((n, len(qs), inst.gate_args_copy()))
            last_was_meas = True
            continue
        # a gate or reset follows a measurement -> previous segment closed
        if last_was_meas:
            close()
            last_was_meas = False
        if n in RESET:
            for q in qs:
                if state.get(q, "off") != "live":
                    state[q] = "pending"
            continue
        cur["gates"] += 1
        for q in qs:
            if state.get(q, "off") != "live":
                if state.get(q, "off") == "off":
                    cur.setdefault("unreset", set()).add(q)
                state[q] = "live"
                cur["newlive"].add(q)
            cur["live"].add(q)
            cur["touched"].add(q)
    if last_was_meas or cur["meas"]:
        close()
    return segs, np.array(det_seg), np.array(ps)


def survival(c, det_seg, ps, nseg, shots, seed, chunk=500_000):
    sampler = c.compile_detector_sampler(seed=seed)
    reach = np.zeros(nseg + 1)
    done = 0
    while done < shots:
        k = min(chunk, shots - done)
        d = sampler.sample(k)
        alive = np.ones(k, bool)
        for s in range(nseg + 1):
            reach[s] += alive.sum()
            m = ps & (det_seg == s)
            if m.any():
                alive &= ~d[:, m].any(1)
        done += k
    return reach / shots


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python -I sahay_live_rounds.py <circuit.stim> [shots] [seed] [grouping] [retention] [chunk]")
    path = sys.argv[1]
    shots = int(float(sys.argv[2])) if len(sys.argv) > 2 else 0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261119
    chunk = int(float(sys.argv[6])) if len(sys.argv) > 6 else 500_000
    c = stim.Circuit(open(path).read()).flattened()
    segs, det_seg, ps = analyse(c)
    # noise per segment: re-scan quickly to tell if gates in segment were noisy (noise count > 0)
    phi = survival(c, det_seg, ps, len(segs), shots, seed, chunk) if shots else None
    print(f"# {path}: {len(segs)} segments, {len(det_seg)} detectors ({ps.sum()} postselected)")
    print("seg  live touched newlive idle  noise  ndet(ps)  meas  phi_start")
    for i, s in enumerate(segs):
        idle = s["live"] - s["touched"]
        nd = int((det_seg == i).sum()); npd = int((ps & (det_seg == i)).sum())
        ms = "+".join(f"{n}{('(' + str(a[0]) + ')') if a else ''}x{k}" for n, k, a in s["meas"])
        ph = f"{phi[i]:.5f}" if phi is not None else "-"
        print(f"{i+1:3d} {len(s['live']):5d} {len(s['touched']):7d} {len(s['newlive']):7d} {len(idle):4d} "
              f"{s['noise']:6d}  {nd:4d}({npd:3d})  {ms}  {ph}")
        if idle:
            print(f"      idle-live: {sorted(idle)}")
        if s.get("unreset"):
            print(f"      used without reset: {sorted(s['unreset'])}")
    if phi is not None:
        print(f"final hard-ps survival {phi[len(segs)]:.5f}")
    if phi is not None and len(sys.argv) > 4:
        groups = [[int(x) - 1 for x in g.split("+")] for g in sys.argv[4].split("|")]
        ret = float(sys.argv[5]) if len(sys.argv) > 5 else None
        for label, key in (("live", "live"), ("touched", "touched")):
            vbar = 0.0; terms = []
            for g in groups:
                q = len(set().union(*[segs[i][key] for i in g]))
                vbar += q * phi[g[0]]; terms.append(f"{q}*{phi[g[0]]:.4f}")
            out = f"[{label}] rounds={len(groups)} Vbar = " + " + ".join(terms) + f" = {vbar:.2f}"
            if ret: out += f"; V_T = {vbar:.2f}/{ret} = {vbar / ret:.1f}"
            print(out)


if __name__ == "__main__":
    main()
