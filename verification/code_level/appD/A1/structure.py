"""Structure of the minimum-weight kept-wrong errors at the first switch.

(1) Row-completion family: for check row (r,j0) of BC(l,7) and each of its four rings, the pair
    row∩ring extends to a unique weight-3 Hamming word y^t{0,1,3}; let c_ring be the third point.
    Claim: K(r,j0) = {c_ring} = {(0,r,j0+1),(0,r+1,j0+1),(1,r-1,j0+2),(1,r,j0+5)}, and
    K = row + Σ_ring (Steane word) + Σ_ring (ring all-ones)   (so K ⊥ I1, odd parity on 4 rings).
(2) Compare with the enumerated set of minimum-weight kept-wrong supports for l = 1..8.
(3) l = 1 with the mirror loading on half 1 (= BC(1,7) itself, Theorem 1).
"""
import itertools, json
import numpy as np
from common import check_matrix, steane_G1, intersect_rowspaces, syndrome_ints, q, rank, ring_matrix
from enum_switch1 import zero_syndrome_sets, ring_parity, kept_wrong

M = 7
HAM = [sorted(((t + s) % 7) for s in (0, 1, 3)) for t in range(7)]
SIMPLEX = [sorted(((t + s) % 7) for s in (0, 2, 3, 4)) for t in range(7)]


def completion(l, r, j0):
    H = check_matrix(l, M)
    row = H[r * M + j0]
    K = []
    rest = row.copy()
    for ring in range(2 * l):
        pos = [j for j in range(M) if row[ring * M + j]]
        if not pos:
            continue
        assert len(pos) == 2
        word = [h for h in HAM if set(pos) <= set(h)]
        assert len(word) == 1
        c = (set(word[0]) - set(pos)).pop()
        K.append(ring * M + c)
        # pair + simplex word (complement of the Hamming word) = complement of {c} = {c} + ring ones
        s = sorted(set(range(7)) - set(word[0]))
        assert s in SIMPLEX
    return sorted(K)


def check_family(l):
    H = check_matrix(l, M); G1 = steane_G1(l); I1 = intersect_rowspaces(G1, H)
    W1 = np.vstack([G1, H]); Pi = ring_matrix(l, M)
    fam = set()
    for r in range(l):
        for j0 in range(M):
            K = completion(l, r, j0)
            closed = [q(0, r, j0 + 1, l, M), q(0, r + 1, j0 + 1, l, M), q(1, r - 1, j0 + 2, l, M), q(1, r, j0 + 5, l, M)]
            assert sorted(K) == sorted(closed), (l, r, j0, K, closed)
            v = np.zeros(14 * l, np.uint8); v[K] = 1
            assert not ((I1.astype(int) @ v) % 2).any()
            # K + (ring ones on its rings) ∈ W1
            rings = sorted({k // M for k in K})
            w = v.copy()
            for rg in rings:
                w ^= Pi[rg]
            assert rank(np.vstack([W1, w])) == rank(W1)
            fam.add(tuple(K))
    return fam


def minimal_kw_supports(l, loading="same"):
    H = check_matrix(l, M)
    if loading == "same":
        G1 = steane_G1(l)
    else:  # mirror on half 1: words y^t S* with S* = -S
        rows = []
        for beta in range(2):
            for i in range(l):
                for t in range(3):
                    v = np.zeros(14 * l, np.uint8)
                    for s in (0, 2, 3, 4):
                        v[q(beta, i, (s + t) if beta == 0 else (-s + t), l, M)] = 1
                    rows.append(v)
        G1 = np.array(rows, np.uint8)
    I1 = intersect_rowspaces(G1, H)
    sy = syndrome_ints(I1)
    Z = zero_syndrome_sets(sy, 14 * l, 6 if l == 1 else 4)
    out = {}
    for w in sorted(Z):
        # pure supports with kept-wrong ring pattern for all three pure types (X,Y,Z all-same)
        sups = [s for s in Z[w] if kept_wrong(ring_parity(s, l), frozenset())]
        if sups:
            out[w] = sups
            break
    dsw = next((w for w in sorted(Z) if any(ring_parity(s, l) for s in Z[w])), None)
    return I1.shape[0], dsw, out


if __name__ == "__main__":
    res = {}
    for l in range(2, 9):
        fam = check_family(l)
        dim, dsw, mk = minimal_kw_supports(l)
        w = min(mk) if mk else None
        S = set(map(tuple, mk[w])) if mk else set()
        res[l] = dict(dimI1=dim, d_switch=dsw, min_pure_kw_weight=w, n_min_supports=len(S),
                      family_size=len(fam), family_subset=fam <= S,
                      extra_supports=[[(x // (l * M), (x % (l * M)) // M, x % M) for x in s] for s in sorted(S - fam)][:8])
        print(l, json.dumps(res[l]))
    for loading in ("same", "mirror"):
        dim, dsw, mk = minimal_kw_supports(1, loading)
        w = min(mk) if mk else None
        print("l=1", loading, "dimI1", dim, "d_switch", dsw, "min pure kept-wrong weight", w,
              "n", len(mk[w]) if mk else 0, "example", mk[w][0] if mk else None)
