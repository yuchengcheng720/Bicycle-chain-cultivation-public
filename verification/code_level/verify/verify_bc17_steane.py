r"""Machine check for the proof of Theorem 1 in App. A.2 (BC(1,7) = Steane + Steane).

Verifies every identity the stabilizer-bookkeeping proof displays, in the
paper convention of Eqs. (1) and (2) (left half = cyclic shifts of supp(a(1,y)) = {0,2,3,4},
right half = reflected positions = shifts of {0,3,4,5}):

  CHECK-1  row supports: L_r = shift_r({0,2,3,4}), R_r = shift_r({0,3,4,5})
  CHECK-2  product identities (rows 3-6 of each half as sums of rows 0-2):
           L3=L0+L2, L5=L0+L1, L6=L1+L2, L4=L0+L1+L2
           R3=R0+R1, R4=R1+R2, R5=R0+R1+R2, R6=R0+R2   (mod-2 support sums)
  CHECK-3  pure-half products (check-row products supported on one half):
           X0*X1*X3 = X^{(L6|0)},  X0*X1*X5 = X^{(0|R2)}
  CHECK-4  the shift r->r+1 maps rows to rows, and the seven shifts of L6 / R2
           cover all seven supports of the respective half
  CHECK-5  per half: the three basis supports are independent, all seven words
           have weight 4, any two distinct words share 2 qubits (so the six
           checks commute), and the word set defines a [[7,1,3]] code
           (k = 7-3-3 = 1, d = 3 by enumeration)
  CHECK-6  BC(1,7): the row span equals W0 (+) W1 (64 words both ways),
           k = 14-6-6 = 2, d = 3 by enumeration over C^\perp \ C

Explicit check-matrix form of the proof (App. A.2):
  CHECK-7  the two displayed matrices H_X and H_S of App. A.2, as built by this script
           (7x14 BC(1,7) check matrix = build_HX(1,7) rows, 6x14 block-diagonal
           Steane matrix [L_i|0]/[0|R_i]); built here and used by CHECK-8
           (no separate output line)
  CHECK-8  the two matrices have equal GF(2) row spaces
           (canonical RREFs identical, rank 6 both)

Exit 0 iff all checks pass.  Output also written to
verify_bc17_steane_output.txt next to this script (same convention as
verify_bb_codes_output.txt).
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bb_codes import build_HX  # noqa: E402

N_HALF = 7
N = 14
S0 = {0, 2, 3, 4}  # supp g = 1+y^2+y^3+y^4  (half 0 pattern)
S1 = {0, 3, 4, 5}  # supp g* = 1+y^3+y^4+y^5 (half 1 pattern)

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)


def shift(s: set[int], r: int) -> frozenset[int]:
    return frozenset((q + r) % N_HALF for q in s)


L = [shift(S0, r) for r in range(N_HALF)]
R = [shift(S1, r) for r in range(N_HALF)]

# row supports from the construction itself (Eq. (2)): left = r+q, right = r-q
H_rows = []
for r in range(N_HALF):
    left = frozenset((r + q) % N_HALF for q in S0)
    right = frozenset((r - q) % N_HALF for q in S0)
    H_rows.append((left, right))


def xor(a: frozenset[int], b: frozenset[int]) -> frozenset[int]:
    return a ^ b


def span_of(basis: list[frozenset[int]]) -> list[frozenset[int]]:
    words: set[frozenset[int]] = set()
    for mask in itertools.product([0, 1], repeat=len(basis)):
        w: frozenset[int] = frozenset()
        for bit, b in zip(mask, basis):
            if bit:
                w = xor(w, b)
        words.add(w)
    return sorted(words, key=sorted)


def dual_of(words: list[frozenset[int]], n: int) -> list[frozenset[int]]:
    """Orthogonal complement under mod-2 pairing, by enumeration over 2^n."""
    out = []
    for bits in itertools.product([0, 1], repeat=n):
        v = frozenset(j for j, b in enumerate(bits) if b)
        if all(len(v & w) % 2 == 0 for w in words):
            out.append(v)
    return out


def gf2_rref(rows: list[list[int]]) -> list[list[int]]:
    """Canonical reduced row-echelon form over GF(2) (identifies the row space)."""
    mat = [row[:] for row in rows]
    piv = 0
    for col in range(N):
        sel = next((i for i in range(piv, len(mat)) if mat[i][col]), None)
        if sel is None:
            continue
        mat[piv], mat[sel] = mat[sel], mat[piv]
        for i in range(len(mat)):
            if i != piv and mat[i][col]:
                mat[i] = [a ^ b for a, b in zip(mat[i], mat[piv])]
        piv += 1
    return mat[:piv]


def matrix_rows(words_by_row: list[tuple[frozenset[int], frozenset[int]]]) -> list[list[int]]:
    """14-bit row vectors from (half-0 support, half-1 support) pairs."""
    out = []
    for left, right in words_by_row:
        row = [0] * N
        for q in left:
            row[q] ^= 1
        for q in right:
            row[N_HALF + q] ^= 1
        out.append(row)
    return out


def main() -> int:
    # CHECK-1: row supports are the claimed shifts
    ok1 = all(left == L[r] and right == R[r] for r, (left, right) in enumerate(H_rows))
    check("CHECK-1 row supports = shifts of {0,2,3,4}/{0,3,4,5}", ok1)

    # CHECK-2: product identities (rows 3-6 as sums of rows 0-2)
    ids = [
        ("L3=L0+L2", L[3], xor(L[0], L[2])),
        ("L5=L0+L1", L[5], xor(L[0], L[1])),
        ("L6=L1+L2", L[6], xor(L[1], L[2])),
        ("L4=L0+L1+L2", L[4], xor(xor(L[0], L[1]), L[2])),
        ("R3=R0+R1", R[3], xor(R[0], R[1])),
        ("R4=R1+R2", R[4], xor(R[1], R[2])),
        ("R5=R0+R1+R2", R[5], xor(xor(R[0], R[1]), R[2])),
        ("R6=R0+R2", R[6], xor(R[0], R[2])),
    ]
    check("CHECK-2 product identities (rows 3-6 as sums of rows 0-2)",
          all(a == b for _, a, b in ids),
          "; ".join(f"{n}: {sorted(a)}" for n, a, b in ids))

    # CHECK-3: pure-half products
    c1_left, c1_right = xor(xor(L[0], L[1]), L[3]), xor(xor(R[0], R[1]), R[3])
    c2_left, c2_right = xor(xor(L[0], L[1]), L[5]), xor(xor(R[0], R[1]), R[5])
    check("CHECK-3a X0*X1*X3 = X^(L6|0)", c1_left == L[6] and c1_right == frozenset(),
          f"left={sorted(c1_left)} right={sorted(c1_right)}")
    check("CHECK-3b X0*X1*X5 = X^(0|R2)", c2_left == frozenset() and c2_right == R[2],
          f"left={sorted(c2_left)} right={sorted(c2_right)}")

    # CHECK-4: shift maps rows to rows; shifts of L6/R2 cover each half's words
    ok_shift = all(
        (frozenset((q + 1) % N_HALF for q in left),
         frozenset((q + 1) % N_HALF for q in right)) == H_rows[(r + 1) % N_HALF]
        for r, (left, right) in enumerate(H_rows)
    )
    check("CHECK-4a shift r->r+1 maps check rows to check rows", ok_shift)
    orbit_L6 = {shift(set(L[6]), r) for r in range(N_HALF)}
    orbit_R2 = {shift(set(R[2]), r) for r in range(N_HALF)}
    check("CHECK-4b shifts of L6 cover all half-0 words", orbit_L6 == set(L))
    check("CHECK-4c shifts of R2 cover all half-1 words", orbit_R2 == set(R))

    # CHECK-5: each half's word set is a Steane stabilizer word set
    W0, W1 = span_of(L[:3]), span_of(R[:3])
    for name, basis, words in (("half 0", L[:3], W0), ("half 1", R[:3], W1)):
        indep = len(words) == 8
        weights = {len(w) for w in words}
        nonzero = [w for w in words if w]
        overlaps = {len(a & b) for a, b in itertools.combinations(nonzero, 2)}
        dual = dual_of(words, N_HALF)
        k = N_HALF - 2 * len(basis)
        d = min(len(v) for v in dual if v not in words)
        check(f"CHECK-5 {name}: 3 independent generators, 8 words", indep)
        check(f"CHECK-5 {name}: all words weight 4, pairwise overlap 2",
              weights == {0, 4} and overlaps == {2},
              f"weights={sorted(weights)} overlaps={sorted(overlaps)}")
        check(f"CHECK-5 {name}: defines [[7,1,3]] (k=1, d=3)", k == 1 and d == 3,
              f"k={k} d={d}")

    # CHECK-6: BC(1,7) row span = W0 (+) W1; k = 2, d = 3
    C = set()
    for mask in itertools.product([0, 1], repeat=N_HALF):
        u: frozenset[int] = frozenset()
        v: frozenset[int] = frozenset()
        for bit, (lu, rv) in zip(mask, H_rows):
            if bit:
                u, v = xor(u, lu), xor(v, rv)
        C.add((u, v))
    direct = {(a, b) for a in W0 for b in W1}
    check("CHECK-6a row span = W0 (+) W1 (64 words each)", C == direct and len(C) == 64)
    # rank via GF(2) elimination on the 7x14 matrix
    mat = []
    for left, right in H_rows:
        row = [0] * N
        for q in left:
            row[q] ^= 1
        for q in right:
            row[N_HALF + q] ^= 1
        mat.append(row)
    piv, r_ref = 0, [row[:] for row in mat]
    for col in range(N):
        sel = next((i for i in range(piv, len(r_ref)) if r_ref[i][col]), None)
        if sel is None:
            continue
        r_ref[piv], r_ref[sel] = r_ref[sel], r_ref[piv]
        for i in range(len(r_ref)):
            if i != piv and r_ref[i][col]:
                r_ref[i] = [a ^ b for a, b in zip(r_ref[i], r_ref[piv])]
        piv += 1
    rank_H = piv
    check("CHECK-6b rank H = 6 (k = 14-6-6 = 2)", rank_H == 6, f"rank={rank_H}")
    # rebuild C as 14-bit vectors for the dual computation
    C_vecs = []
    for u, v in C:
        row = [0] * N
        for q in u:
            row[q] = 1
        for q in v:
            row[N_HALF + q] = 1
        C_vecs.append(frozenset(j for j, b in enumerate(row) if b))
    dual_C = dual_of(C_vecs, N)
    d = min(len(v) for v in dual_C if v not in set(C_vecs))
    check("CHECK-6c d(BC(1,7)) = 3 by enumeration", d == 3, f"d={d}")

    # The two displayed matrices of App. A.2, as built by this script's
    # constructions.
    hx = build_HX(1, 7)  # row j0 = (L_{j0} | R_{j0}) in (half 0 | half 1) column order
    expected_x = [[int(b) for b in row] for row in hx]
    expected_s = matrix_rows(
        [(L[i], frozenset()) for i in range(3)] + [(frozenset(), R[i]) for i in range(3)]
    )

    # CHECK-8: the two displayed matrices span the same GF(2) row space
    rref_x, rref_s = gf2_rref(expected_x), gf2_rref(expected_s)
    check("CHECK-8 row spaces of the two matrices are equal (canonical RREF)",
          rref_x == rref_s, f"rank={len(rref_x)}")

    print(f"\n{'ALL CHECKS PASS' if not failures else 'FAILURES: ' + ', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "verify_bc17_steane_output.txt")
    with open(out, "w", encoding="utf-8") as f:
        sys_stdout = sys.stdout
        sys.stdout = f  # type: ignore[assignment]
        try:
            code = main()
        finally:
            sys.stdout = sys_stdout
    print(open(out, encoding="utf-8").read(), end="")
    sys.exit(code)
