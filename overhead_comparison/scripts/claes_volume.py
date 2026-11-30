"""Claes et al. (arXiv:2509.05232 v2) entries of Table IV, recounted from its Fig. 1 under our convention.

No code is published. claes_fig1_steps.py reads the two step curves of SpacetimeVolume.pdf (its arXiv source,
Fig. 1 bottom): qubits activated so far (fraction of the full count, which only grows) and the fraction of
attempts surviving, per cell. The cells below are those readings; qubit counts are the fractions times the
full count (94 for d=3, 236 for d=5), which come out as integers. Labels are the cell labels of the figure.
Our round definition: the 'Half-stabilize + Deform' cell has no measurement and joins the following 'Check T';
the final 'Escaped' cell (full code once more at the final survival, like Chen's PerfMeas term, i.e. the
noise-free readout) is dropped. The rounds on the escaped code ('d=7/d=11 Stabilize') are kept.
The retention and error rate are those of the operating point marked in its Fig. 2 (claes_fig2_stars.py):
d=3 keep 0.343 at 1.34e-6; d=5 keep 0.0140 at about 1.5e-9 (both already doubled). Qubits only grow,
so V_T is an upper bound on our live-qubit count.
Usage: python -I claes_volume.py
"""
D3 = [("T encode", 9, 1.0), ("d=3 stabilize", 17, 1.0), ("half-stabilize+deform", 21, 0.8878), ("check T", 26, 0.8878),
      ("check T", 26, 0.8072), ("finish+undeform", 26, 0.6534)] + [("d=7 stabilize", 94, 0.487)] * 3
D5 = [("T encode", 9, 1.0), ("d=3 stabilize", 17, 1.0), ("half-stabilize+deform", 21, 0.8856), ("check T", 26, 0.8856),
      ("check T", 26, 0.8044), ("finish+undeform", 40, 0.6505), ("d=5 stabilize+expand", 55, 0.4848),
      ("deform+half-stabilize", 67, 0.3717), ("check T", 76, 0.3717), ("check T", 76, 0.2799),
      ("finish+undeform", 76, 0.0884)] + [("d=11 stabilize", 236, 0.0267)] * 3


def vbar(cells):
    v, merge = 0.0, None
    for name, n, phi in cells:
        if "deform" in name and "undeform" not in name:   # no measurement: join the next cell
            merge = phi
            continue
        v += n * (merge if merge is not None else phi)       # merged round: max qubits (the later cell), first phi
        merge = None
    return v


for d, cells, keep, err in ((3, D3, 0.343, "1.34e-6"), (5, D5, 0.0140, "~1.5e-9")):
    v = vbar(cells)
    print(f"d={d}: Vbar = {v:.2f}  V_T = {v:.2f}/{keep} = {v / keep:.0f}  at {err}")
