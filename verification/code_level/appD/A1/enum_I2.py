"""Errors on BC(l,7) data (embedded positions only) seen by the second-switch
first-layer detectors I2 = rowspace(G2) ∩ rowspace(H13) (App. C.1, window framework).

For E = X(u)Z(v) on the 14l embedded qubits with u, v ⊥ I2 (pairing over embedded positions; I2 has
X- and Z-type copies by self-duality), the ring parity on a 13-ring equals the parity on its 7 embedded
positions, i.e. on the BC(l,7) ring.  Report: dim I2, min weight harmful (odd on some ring), min weight
kept-wrong (criterion of enum_switch1.kept_wrong), and whether those errors lie in the BC(l,7)
normalizer (u, v ⊥ H7) -- if not, any hard-postselected BC(l,7) stabilizer round before the double
check detects them.
usage: python enum_I2.py L [L ...] [--wmax 5]
"""
import sys, json
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
from collections import Counter, defaultdict
import numpy as np
from common import embed13, intersect_rowspaces, syndrome_ints, check_matrix, rank
from enum_switch1 import zero_syndrome_sets, ring_parity, kept_wrong

M = 7


def run(l, wmax):
    cols, G2, H13 = embed13(l)
    I2 = intersect_rowspaces(G2, H13)
    I2e = I2[:, cols]               # restriction to embedded positions, BC7 qubit order
    H7 = check_matrix(l, M)
    sy = syndrome_ints(I2e)
    sy7 = syndrome_ints(H7)         # BC7 syndrome (normalizer test)
    n = 14 * l
    Z = zero_syndrome_sets(sy, n, wmax)
    Zl = [u for w in sorted(Z) for u in Z[w]]
    harm = next((w for w in sorted(Z) if any(ring_parity(s, l) for s in Z[w])), None)
    errs = set((u, ()) for u in Zl) | set(((), u) for u in Zl)
    Zs = [(u, frozenset(u)) for u in Zl]
    for u, su in Zs:
        for v, sv in Zs:
            if len(su | sv) <= wmax:
                errs.add((u, v))
    kw = defaultdict(Counter)
    innorm = Counter()
    ex = {}
    for u, v in errs:
        w = len(set(u) | set(v))
        Rx, Rz = ring_parity(u, l), ring_parity(v, l)
        if kept_wrong(Rx, Rz):
            free = len(Rx)
            kw[w][f"|R|={len(Rx | Rz)}," + ("Z-only-even" if free == 0 else "X/Y-involved")] += 1
            s7u = 0
            for a in u:
                s7u ^= int(sy7[a])
            s7v = 0
            for a in v:
                s7v ^= int(sy7[a])
            innorm[(w, s7u == 0 and s7v == 0)] += 1
            if w not in ex:
                ex[w] = {"u": [(a // (l * M), (a % (l * M)) // M, a % M) for a in u],
                         "v": [(a // (l * M), (a % (l * M)) // M, a % M) for a in v]}
    out = dict(l=l, dimI2=int(I2.shape[0]), rank_I2_restricted=rank(I2e) if I2e.size else 0,
               n_zero_sets={w: len(Z[w]) for w in Z}, min_harmful_weight_embedded_only=harm,
               kept_wrong={w: dict(kw[w]) for w in sorted(kw)},
               min_kept_wrong=min(kw) if kw else None,
               kept_wrong_in_BC7_normalizer={f"w{w}:{b}": c for (w, b), c in sorted(innorm.items())},
               example=ex)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    wmax = 5
    if "--wmax" in a:
        k = a.index("--wmax"); wmax = int(a[k + 1]); del a[k:k + 2]
    for L in map(int, a):
        print(json.dumps(run(L, wmax), default=str)); sys.stdout.flush()
    _rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    print("peak_RSS_MB", _rss)
