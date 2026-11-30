"""Recompute the Sahay et al. (arXiv:2509.05212) entry of Table IV (App. E.3) under our convention.

Inputs (from github.com/kaavyas99/MSC_foldedH, not vendored; pass local paths):
  data/all_paper_data_v2.csv          md5 2c7fcabe1ffbbf29a569697481ade967
  sample_circuits/fd3_baseline_ckt.stim  md5 d45e73ded90cb0cd183b1f1a6b94178b

Usage:
  python -I sahay_volume.py <csv> <stim> [shots=2000000]

1. Error rate / retention: row c=Tcirqhandoff-hookinj-g3-3ps1_stabe7x3 (exact H_XY handoff, d2=7,
   p=1e-3).  Custom counts C<g>/E<g> (no error / error at gap g); keeping gap >= g gives
   retention kept/shots and LER errors/kept.  Operating point: largest retention with LER <= 1e-6.
2. Rounds: the stim circuit is split at each measurement instruction (a round); the noiseless
   final round(s) are dropped.  Postselected detectors are those without a 4th coordinate or
   with coordinate[3] == 1; the fraction of attempts reaching each round is sampled.
   Round qubit counts used in the paper: 17, 17, 16 (13 data + GHZ(3)), 16, 25, 97, 97, 97
   (the second check touches only 12 qubits in the Y circuit, but 16 are active).
Expected output: Vbar = 260.5, retention 0.4030, LER 9.63e-7, V_T = 646.
"""
import csv
import json
import sys

import numpy as np
import stim

ROW = "Tcirqhandoff-hookinj-g3-3ps1_stabe7x3"
QUBITS = [17, 17, 16, 16, 25, 97, 97, 97]


def operating_point(path, target=1e-6):
    for r in csv.reader(open(path)):
        if r[0].strip() == "shots":
            continue
        m = json.loads(r[6])
        if m.get("c") != ROW or m.get("p") != 0.001:
            continue
        shots = int(r[0])
        cc = json.loads(r[7])
        ok = {int(k[1:]): v for k, v in cc.items() if k[0] == "C"}
        bad = {int(k[1:]): v for k, v in cc.items() if k[0] == "E"}
        kept = err = 0
        best = None
        for g in sorted(set(ok) | set(bad), reverse=True):
            kept += ok.get(g, 0) + bad.get(g, 0)
            err += bad.get(g, 0)
            if err / kept <= target:
                best = (g, kept / shots, err / kept, err)
        return shots, best
    raise SystemExit("row not found")


def round_fractions(path, shots):
    c = stim.Circuit(open(path).read()).flattened()
    nseg = 0
    det_seg, ps = [], []
    for inst in c:
        if inst.name == "DETECTOR":
            a = inst.gate_args_copy()
            det_seg.append(nseg)
            ps.append(len(a) < 4 or a[3] == 1.0)
        elif inst.name in ("M", "MX", "MY", "MR", "MRX", "MPP"):
            nseg += 1
    det_seg, ps = np.array(det_seg), np.array(ps)
    d = c.compile_detector_sampler(seed=1).sample(shots)
    alive = np.ones(shots, bool)
    phi = [1.0]
    for k in range(1, len(QUBITS)):
        m = ps & (det_seg == k)
        if m.any():
            alive &= ~d[:, m].any(1)
        phi.append(alive.mean())
    return phi


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: python -I sahay_volume.py <csv> <stim> [shots=2000000]")
    csv_path, stim_path = sys.argv[1], sys.argv[2]
    nshots = int(sys.argv[3]) if len(sys.argv) > 3 else 2_000_000
    shots, (g, ret, ler, nerr) = operating_point(csv_path)
    phi = round_fractions(stim_path, nshots)
    vbar = sum(q * f for q, f in zip(QUBITS, phi))
    print(f"row {ROW}: shots {shots}, gap>={g}, retention {ret:.4f}, LER {ler:.3e} ({nerr} errors)")
    print("phi per round:", " ".join(f"{f:.3f}" for f in phi))
    print(f"Vbar = {vbar:.1f}, V_T = {vbar / ret:.0f}")


if __name__ == "__main__":
    main()
