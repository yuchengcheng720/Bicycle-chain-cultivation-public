"""Independent verification of bicycle-chain code parameters [[n,k,d]] for the paper abstract.

Construction (same as bc_algebra/bc_code.py at the repository root, re-derived
independently in this file):
  a = 1 + y^3 + x y^2 + x y^4 over GF(2)[x,y]/(x^l-1, y^m-1), b = a^dagger (x->x^-1, y->y^-1),
  H_X = H_Z = [A | A^T] with A = circulant support of a on the (i,j) torus,
  data qubit (beta,i,j) -> beta*l*m + i*m + j, check (i0,j0) -> i0*m + j0.

For each (l,m):
  - k = n - rank(H_X) - rank(H_Z)  (CSS; H_X = H_Z here)
  - d: CSS distance = min(d_X, d_Z); by self-dual symmetry d_X = d_Z.
    d_X = min weight over ker(H_Z) \\ rowspace(H_X).
    Exact via MILP (HiGHS through scipy.optimize.milp): one MILP per quotient bit
    (every nonzero logical class has some quotient bit = 1, so k MILPs cover all classes);
    cross-checked by exhaustive enumeration up to a small weight for the smaller codes.
"""
from __future__ import annotations

import sys
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

A_MONO = [(0, 0), (0, 3), (1, 2), (1, 4)]  # a = 1 + y^3 + x y^2 + x y^4


def build_HX(l: int, m: int, mono=A_MONO) -> np.ndarray:
    lm = l * m
    HX = np.zeros((lm, 2 * lm), np.uint8)
    for i0 in range(l):
        for j0 in range(m):
            r = i0 * m + j0
            for dx, dy in mono:
                HX[r, ((i0 + dx) % l) * m + (j0 + dy) % m] ^= 1
                HX[r, lm + ((i0 - dx) % l) * m + (j0 - dy) % m] ^= 1
    return HX


# ---------- GF(2) linear algebra on python-int rows (bit i = column i) ----------

def gf2_rref(rows: list[int], ncols: int) -> tuple[list[int], list[int]]:
    """Incremental RREF; returns (basis_rows, pivots). Bit i of an int = column i."""
    basis: list[int] = []
    pivots: list[int] = []
    for r in rows:
        cur = r
        for p, b in zip(pivots, basis):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            p = cur.bit_length() - 1
            for idx, b in enumerate(basis):
                if (b >> p) & 1:
                    basis[idx] = b ^ cur
            pivots.append(p)
            basis.append(cur)
    assert all(p < ncols for p in pivots)
    return basis, pivots


def rows_to_ints(mat: np.ndarray) -> list[int]:
    out = []
    for row in mat:
        v = 0
        for j in np.nonzero(row)[0]:
            v |= 1 << int(j)
        out.append(v)
    return out


def rank_gf2(mat: np.ndarray) -> int:
    return len(gf2_rref(rows_to_ints(mat), mat.shape[1])[1])


def kernel_basis(H: np.ndarray) -> list[int]:
    """Basis (int rows) of the right-kernel of GF(2) matrix H."""
    n = H.shape[1]
    rref, pivots = gf2_rref(rows_to_ints(H), n)
    pivot_set = set(pivots)
    basis = []
    for f in (c for c in range(n) if c not in pivot_set):
        v = 1 << f
        for r, p in zip(rref, pivots):
            if (r >> f) & 1:
                v ^= 1 << p  # x_p = r_p[f]; only the pivot unit vector, not the full row
        basis.append(v)
    return basis


def in_span(v: int, rref: list[int], pivots: list[int]) -> bool:
    cur = v
    for p, b in zip(pivots, rref):
        if (cur >> p) & 1:
            cur ^= b
    return cur == 0


# ---------- logical structure ----------

def logical_quotient(HX: np.ndarray, HZ: np.ndarray) -> tuple[list[int], int]:
    """Rows L (k ints) with: for v in ker(HZ):  v in rowspace(HX)  <=>  L_i . v = 0 for all i.

    L_i are drawn from ker(HX) (so they vanish on rowspace(HX)); their pairings with a
    complement W of rowspace(HX) in ker(HZ) are linearly independent.
    Returns (L_rows, k)."""
    n = HX.shape[1]
    kerHZ = kernel_basis(HZ)
    rref_X, piv_X = gf2_rref(rows_to_ints(HX), n)
    # complement W of rowspace(HX) inside ker(HZ): test membership against rowspace+[W] jointly
    W: list[int] = []
    for v in kerHZ:
        rr, pp = gf2_rref(rows_to_ints(HX).copy() + W, n)
        if not in_span(v, rr, pp):
            W.append(v)
    k = len(W)
    assert k == n - 2 * rank_gf2(HX), (k, n, rank_gf2(HX))
    # candidate L rows from ker(HX), keep those with nonzero pairing on W, pick independent vals
    cands = []
    for cand in kernel_basis(HX):
        val = 0
        for t, w in enumerate(W):
            if bin(cand & w).count("1") & 1:
                val |= 1 << t
        if val:
            cands.append((cand, val))
    Lrows: list[int] = []
    val_basis: list[int] = []
    val_piv: list[int] = []
    for cand, val in cands:
        cur = val
        for p, b in zip(val_piv, val_basis):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            p = cur.bit_length() - 1
            for idx, b in enumerate(val_basis):
                if (b >> p) & 1:
                    val_basis[idx] = b ^ cur
            val_piv.append(p)
            val_basis.append(cur)
            Lrows.append(cand)
        if len(Lrows) == k:
            break
    assert len(Lrows) == k
    return Lrows, k


def distance_milp(HX: np.ndarray, HZ: np.ndarray, Lrows: list[int],
                  verbose: bool = True) -> tuple[int | None, np.ndarray | None]:
    """Exact CSS distance via |L| MILPs. Returns (d, witness support)."""
    n = HX.shape[1]
    lm = HZ.shape[0]
    best_d, best_x = None, None
    for i, Lrow in enumerate(Lrows):
        # variables: x[0..n-1] binary; t[0..lm-1] parity slacks; s coset slack
        nv = n + lm + 1
        c = np.zeros(nv)
        c[:n] = 1.0
        rows, lb, ub = [], [], []
        for r in range(lm):
            row = np.zeros(nv)
            row[:n] = HZ[r]
            row[n + r] = -2.0
            rows.append(row)
            lb.append(0.0)
            ub.append(0.0)
        row = np.zeros(nv)
        for j in range(n):
            if (Lrow >> j) & 1:
                row[j] = 1.0
        row[n + lm] = -2.0
        rows.append(row)
        lb.append(1.0)  # L.x - 2s = 1
        ub.append(1.0)
        integrality = np.ones(nv)
        lower = np.zeros(nv)
        upper = np.concatenate([np.ones(n), np.full(lm, np.ceil(lm / 2)), np.full(1, np.ceil(n / 2))])
        res = milp(c=c, constraints=LinearConstraint(np.array(rows), np.array(lb), np.array(ub)),
                   integrality=integrality, bounds=Bounds(lower, upper))
        if not res.success:
            if verbose:
                print(f"  MILP[{i}]: not solved: {res.message}")
            continue
        wt = int(round(res.fun))
        if verbose:
            print(f"  MILP[{i}]: min weight among classes with quotient bit {i} = 1  ->  {wt}")
        if best_d is None or wt < best_d:
            best_d, best_x = wt, np.round(res.x[:n]).astype(np.uint8)
    return best_d, best_x


def enum_min_logical(HX: np.ndarray, HZ: np.ndarray, Lrows: list[int],
                     max_weight: int, batch: int = 200_000) -> tuple[int | None, int]:
    """Exhaustive min weight <= max_weight of v in ker(HZ) with L.v != 0 (bit-packed columns)."""
    n = HX.shape[1]
    lm = HZ.shape[0]
    nL = len(Lrows)
    nw = (lm + 63) // 64  # words to pack the lm-bit syndrome
    # HZc[j] = bitmask (nw words) of check column j ; LTc[j] = k-bit mask of L-column j
    HZc = np.zeros((n, nw), np.uint64)
    LTc = np.zeros(n, np.uint64)
    for j in range(n):
        for r in np.nonzero(HZ[:, j])[0]:
            HZc[j, int(r) // 64] |= np.uint64(1) << np.uint64(int(r) % 64)
        for i, Lrow in enumerate(Lrows):
            if (Lrow >> j) & 1:
                LTc[j] |= np.uint64(1) << np.uint64(i)
    checked = 0
    gen = combinations(range(n), 1)
    for w in range(1, max_weight + 1):
        gen = combinations(range(n), w)
        while True:
            batch_rows = [next(gen, None) for _ in range(batch)]
            batch_rows = [b for b in batch_rows if b is not None]
            if not batch_rows:
                break
            idx = np.array(batch_rows, dtype=np.int32)  # (b, w)
            checked += idx.shape[0]
            syn = np.zeros((idx.shape[0], nw), np.uint64)
            lbits = np.zeros(idx.shape[0], np.uint64)
            for t in range(w):
                syn ^= HZc[idx[:, t]]
                lbits ^= LTc[idx[:, t]]
            hit = (~syn.any(axis=1)) & (lbits != 0)
            if hit.any():
                return w, checked
    return None, checked


def analyze(l: int, m: int, enum_w: int | None = None) -> tuple[int, int | None]:
    n = 2 * l * m
    print(f"\n=== BC({l},{m}): n = {n} ===")
    HX = build_HX(l, m)
    HZ = HX.copy()  # project convention: H_X = H_Z = [A | A^T]
    rk = rank_gf2(HX)
    k = n - 2 * rk
    print(f"rank(H_X) = {rk} / {l*m} rows  ->  k = {k}")
    Lrows, kk = logical_quotient(HX, HZ)
    assert kk == k
    if enum_w:
        w_found, checked = enum_min_logical(HX, HZ, Lrows, enum_w)
        print(f"enumeration wt<={enum_w}: min nontrivial logical = {w_found}  ({checked} candidates)")
    d, x = distance_milp(HX, HZ, Lrows)
    if x is not None:
        supp = np.nonzero(x)[0].tolist()
        print(f"=> d = {d} (exact via MILP), witness support = {supp}")
    else:
        print("=> MILP failed")
    return k, d


# The runs recorded in verify_bb_codes_output.txt, in file order: (l, m, enumeration bound or None).
# The groups are separated by one extra blank line in that file.
ARCHIVE_GROUPS = [
    [(3, 7, 5), (5, 7, 5), (5, 13, None)],
    [(3, 13, None)],
    [(4, 7, None), (6, 7, None), (7, 7, None), (1, 13, None), (2, 13, None), (4, 13, None)],
    [(l, m, None) for m in (3, 5, 9, 11) for l in (1, 2, 3)],
    [(1, 7, None), (2, 7, None)],
]

USAGE = """usage: python verify_bb_codes.py [sanity | candidates | archive]
  sanity      (default) BC(3,7): k = 6, d = 6, with exhaustive enumeration up to weight 5
  candidates  BC(5,7), BC(7,5), BC(5,13), BC(13,5)
  archive     every run recorded in verify_bb_codes_output.txt, in the same order and layout"""


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "sanity"
    if which in ("-h", "--help"):
        print(USAGE)
        sys.exit(0)
    if which == "archive":
        for g, group in enumerate(ARCHIVE_GROUPS):
            if g:
                print()
            for (l, m, enum_w) in group:
                analyze(l, m, enum_w=enum_w)
    elif which == "sanity":
        # (3,7) must reproduce [[42,6,6]]: k=6, d=6 (enumeration certifies no logical of wt<=5)
        analyze(3, 7, enum_w=5)
    elif which == "candidates":
        for (l, m) in [(5, 7), (7, 5), (5, 13), (13, 5)]:
            analyze(l, m)
    else:
        print(USAGE, file=sys.stderr)
        sys.exit(2)
