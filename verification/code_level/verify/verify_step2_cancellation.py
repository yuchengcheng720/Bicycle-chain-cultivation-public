r"""Cancellation residuals behind the same-class pairs of the second switch (App. C.3,
"Second switch (Stage 3): BC(l,7) plus Bell pairs to BC(l,13)"): the pairs of one
syndrome class on one ring (Lemma 11 (iii)) lie in W_2.

Machine-checks, for l = 3..8 (l-independence) and every slice r in Z_l:
  (1) the per-j residue of row13(r,j) XOR row7(r,j) over ALL j in Z_13, on the
      half-1 rings (1,r) and (1,r-1) (and the half-0 rings for completeness);
  (2) the three anchors of the row identities after Lemma 11 (App. C.3):
      j=0 -> {0,6} on (1,r), (1,r-1) empty; j=2 -> {2,8} on (1,r) plus {0,6} on
      (1,r-1); {5,11} = row13(r,11) XOR row7(r,5) on ring (0,r);
  (3) an EXPLICIT row-sum decomposition for each of the 20 same-syndrome class
      pairs of Lemma 11 (iii) (rows: H13 rows, embedded row7 rows, Bell
      rows; neighbor slices r+-1 where marked), verified as full 26l-bit
      identities, position by position;
  (4) a generic GF(2) rowspace-membership certificate: each pair vector lies in
      W2 = rowspace(G2) + rowspace(H13), with the rank bookkeeping of App. C.3
      (rank G2 = 12l, rank H13 = 12l, dim W2 = 24l - dim I2 = 21l (-4 at 5|l),
      matching dim I2 = 3l (+4 at 5|l));
  (5) exhaustiveness of the atomic rule: among ALL (j13, j7) in Z_13 x Z_7 the
      clean combinations (residue weight <= 2 on every touched ring) are exactly
      the six "difference-6" atoms of the general rule below.

Construction (App. C.3 opening support rules; embedding C = (0,6)):
  bit (beta,i,j) <-> column beta*13l + 13i + j; rings (beta,i); positions j in Z_13.
  row13(x,j)  BC(l,13) check row (x,j) (a = 1+y^3+xy^2+xy^4, reflected on half 1):
    half 0: ring (0,x) at {j, j+3}, ring (0,x+1) at {j+2, j+4}    (mod l, mod 13)
    half 1: ring (1,x) at {j, j-3}, ring (1,x-1) at {j-2, j-4}    (mod l, mod 13)
  row7(x,j)   embedded image of the BC(l,7) row (x,j): same pattern, positions
    taken mod 7 FIRST and then shifted by C_beta (C_0 = 0, C_1 = 6); c = j mod 7:
    half 0: ring (0,x) at {c, c+3}, ring (0,x+1) at {c+2, c+4}          (mod 7)
    half 1: ring (1,x) at {c+6, (c-3)+6}, ring (1,x-1) at {(c-2)+6, (c-4)+6}
  Bell(beta,u;x)  ZZ support row of pair u on ring (beta,x); u in {0,1,2} in
    pair-list order:
    beta 0: u=0 -> {7,8}, u=1 -> {9,12}, u=2 -> {10,11}
    beta 1: u=0 -> {0,3}, u=1 -> {1,2}, u=2 -> {4,5}

Index conventions: ALL script indices are 0-based and paper-faithful
(j in Z_13, Bell u in {0,1,2}, slices r in Z_l).  The generator index k of
Lemma 10 appears only in probe C3 and is 0-based as in the paper:
script S_0,S_1,S_2 = the paper's position sets Omega_0,Omega_1,Omega_2.

Probes (PASS/FAIL per line; FAIL lines state the actual machine value):
  C0   sanity: XOR of the 13 row13 rows of any slice is zero (the per-slice
       relations quoted in the proof of Lemma 10), and row7(r,j) is
       7-periodic in j (it depends only on j mod 7).
  C1   the three anchors above (l = 3..8, every slice r).
  C2   the full 13-row residue table (rings (0,r), (0,r+1), (1,r), (1,r-1))
       equals the frozen table R below, for l = 3..8 and every slice r (l- and
       r-independent, as the support rules dictate).
  C3   syndromes: with v_k(x) = XOR of row13(x,j), j in S_k, the 26 basic syndromes
       c(beta,0,j) reproduce the class partition of Table III, are
       translation covariant c(beta,i,j) = cyclic slot shift of c(beta,0,j), and
       hence the same-syndrome pairs on any ring are exactly the 20 within-class
       pairs (l = 3..8).
  C4   all 20 class pairs carry the explicit row-sum decomposition of table D
       below, verified position by position (full-vector identity), and the 20
       decomposed pairs coincide with the 20 within-class pairs (nothing left
       uncovered) (l = 3..8, every slice r).
  C5   generic GF(2) membership: each pair vector lies in rowspace(G2)+rowspace(H13)
       (G2 = 7l embedded row7 rows + 6l Bell rows); rank checks as in App. C.3
       (l = 3..8).
  C6   atom enumeration: the clean combinations among all (j13, j7) are exactly
         (j, j)   j in {0,1,2}:  pair {j, j+6} on ring (1,r);  j=2 spills {0,6}
                                 onto ring (1,r-1) -- the j=0 atom at slice r-1;
         (c+6, c) c in {4,5,6}:  pair {c, c+6} on ring (0,r);  c=4 spills {6,12}
                                 onto ring (0,r+1) -- the c=6 atom at slice r+1;
       every other combination has residue weight >= 3 on some touched ring.

Machine-readable tables appended to the output:
  R   the 13-row residue table (j -> per-ring residue sets, ring-relative).
  A   the six clean atoms ((j13, j7) -> per-ring residue pairs).
  D   the 20 class-pair decompositions (beta, pair -> row list).

Exit 0 iff no probe fails.
"""
from __future__ import annotations

import os
import sys

M13 = 13                      # positions per ring, second switch
M7 = 7                        # positions per ring, embedded BC(l,7)
C = (0, 6)                    # embedding shift per half
SSETS = [(1, 2, 7, 8),        # script k = 0 (paper Omega_0)
         (1, 3, 4, 7, 9, 10),  # script k = 1 (paper Omega_1)
         (1, 3, 5, 7, 9, 11)]  # script k = 2 (paper Omega_2)
BELL = {0: ((7, 8), (9, 12), (10, 11)),
        1: ((0, 3), (1, 2), (4, 5))}
EXP_CLS = {0: [{0}, {1}, {2}, {3}, {4, 5, 10, 11}, {6, 9, 12}, {7, 8}],
           1: [{0, 3, 6}, {1, 2, 7, 8}, {4, 5}, {9}, {10}, {11}, {12}]}
LVALS = [3, 4, 5, 6, 7, 8]

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)
    return ok


# ---------------- GF(2) linear algebra on python-int rows (bit k = column k) ---------------

def gf2_rref(rows: list[int], ncols: int) -> tuple[list[int], list[int]]:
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
                    basis[idx] ^= cur
            pivots.append(p)
            basis.append(cur)
    assert all(p < ncols for p in pivots)
    return basis, pivots


def rank_gf2(rows: list[int], ncols: int) -> int:
    return len(gf2_rref(rows, ncols)[1])


def in_span(v: int, basis: list[int], pivots: list[int]) -> bool:
    cur = v
    for p, b in zip(pivots, basis):
        if (cur >> p) & 1:
            cur ^= b
    return cur == 0


# ---------------- code construction -------------------------------------------------

def bit_index(l: int, beta: int, i: int, j: int) -> int:
    return beta * 13 * l + 13 * i + j


def _mask(l: int, quad) -> int:
    m = 0
    for (beta, i, j) in quad:
        m |= 1 << bit_index(l, beta, i, j)
    return m


def row13(l: int, x: int, j: int) -> int:
    """BC(l,13) check row (x,j): {j,j+3}@(0,x), {j+2,j+4}@(0,x+1);
    {j,j-3}@(1,x), {j-2,j-4}@(1,x-1)  (rings mod l, positions mod 13)."""
    return _mask(l, [(0, x, j % M13), (0, x, (j + 3) % M13),
                     (0, (x + 1) % l, (j + 2) % M13), (0, (x + 1) % l, (j + 4) % M13),
                     (1, x, j % M13), (1, x, (j - 3) % M13),
                     (1, (x - 1) % l, (j - 2) % M13), (1, (x - 1) % l, (j - 4) % M13)])


def row7(l: int, x: int, j: int) -> int:
    """Embedded BC(l,7) row (x,j): positions mod 7 first, then shift C_beta
    (half-1 positions all land in 6..12, half-0 in 0..6: no second wrap)."""
    c = j % M7
    return _mask(l, [(0, x, c), (0, x, (c + 3) % M7),
                     (0, (x + 1) % l, (c + 2) % M7), (0, (x + 1) % l, (c + 4) % M7),
                     (1, x, c + C[1]), (1, x, ((c - 3) % M7) + C[1]),
                     (1, (x - 1) % l, ((c - 2) % M7) + C[1]),
                     (1, (x - 1) % l, ((c - 4) % M7) + C[1])])


def bell(l: int, beta: int, u: int, x: int) -> int:
    a, b = BELL[beta][u]
    return _mask(l, [(beta, x, a), (beta, x, b)])


def ring_positions(l: int, mask: int, beta: int, i: int) -> set[int]:
    seg = (mask >> bit_index(l, beta, i, 0)) & ((1 << M13) - 1)
    return {j for j in range(M13) if (seg >> j) & 1}


def touched_rings(l: int, r: int) -> list[tuple[int, int]]:
    """The four rings touched by a row of slice r: (0,r), (0,r+1), (1,r), (1,r-1)."""
    return [(0, r % l), (0, (r + 1) % l), (1, r % l), (1, (r - 1) % l)]


def residues(l: int, mask: int, r: int) -> dict[tuple[int, int], set[int]]:
    return {(beta, i): ring_positions(l, mask, beta, i) for (beta, i) in touched_rings(l, r)}


def fmt_set(s: set[int]) -> str:
    return "{" + ",".join(str(j) for j in sorted(s)) + "}" if s else "{}"


# ---------------- frozen expected data (hand-derived; machine-confirmed below) ---------

# Per-j residue table of row13(r,j) XOR row7(r,j), ring-relative positions, ring
# order (0,r), (0,r+1), (1,r), (1,r-1).  Clean only for j in {0,1,2}.
EXPECTED_TABLE: dict[int, tuple[set, set, set, set]] = {
    0:  (set(), set(), {0, 6}, set()),
    1:  (set(), set(), {1, 7}, set()),
    2:  (set(), set(), {2, 8}, {0, 6}),
    3:  (set(), {0, 7}, {0, 3, 6, 9}, {1, 7}),
    4:  ({0, 7}, {1, 8}, {1, 4, 7, 10}, {0, 2, 6, 8}),
    5:  ({1, 8}, {0, 2, 7, 9}, {2, 5, 8, 11}, {1, 3, 7, 9}),
    6:  ({2, 9}, {1, 3, 8, 10}, {3, 6, 9, 12}, {2, 4, 8, 10}),
    7:  ({0, 3, 7, 10}, {2, 4, 9, 11}, {4, 6, 7, 10}, {3, 5, 9, 11}),
    8:  ({1, 4, 8, 11}, {3, 5, 10, 12}, {5, 7, 8, 11}, {4, 6, 10, 12}),
    9:  ({2, 5, 9, 12}, {0, 4, 6, 11}, {6, 8, 9, 12}, {5, 6, 7, 11}),
    10: ({0, 3, 6, 10}, {0, 1, 5, 12}, {6, 7, 9, 10}, {6, 7, 8, 12}),
    11: ({0, 1, 4, 11}, {0, 1, 2, 6}, {7, 8, 10, 11}, {6, 7, 8, 9}),
    12: ({1, 2, 5, 12}, {0, 1, 2, 3}, {8, 9, 11, 12}, {7, 8, 9, 10}),
}

# The 20 explicit class-pair decompositions (App. C.3, after Lemma 11).  Row
# descriptors: ("r13", slice_off, j) / ("r7", slice_off, j) / ("bell", beta, u,
# slice_off), slice_off in {0, +1, -1} relative to the pair's slice r.
DECOMP20: list[tuple[int, tuple[int, int], list[tuple]]] = [
    # half 0, ring (0,r)
    (0, (7, 8),   [("bell", 0, 0, 0)]),
    (0, (10, 11), [("bell", 0, 2, 0)]),
    (0, (9, 12),  [("bell", 0, 1, 0)]),
    (0, (5, 11),  [("r13", 0, 11), ("r7", 0, 5)]),
    (0, (5, 10),  [("r13", 0, 11), ("r7", 0, 5), ("bell", 0, 2, 0)]),
    (0, (6, 12),  [("r13", 0, 12), ("r7", 0, 6)]),
    (0, (6, 9),   [("r13", 0, 12), ("r7", 0, 6), ("bell", 0, 1, 0)]),
    (0, (4, 10),  [("r13", 0, 10), ("r7", 0, 4), ("r13", +1, 12), ("r7", +1, 6)]),
    (0, (4, 11),  [("r13", 0, 10), ("r7", 0, 4), ("r13", +1, 12), ("r7", +1, 6),
                   ("bell", 0, 2, 0)]),
    (0, (4, 5),   [("r13", 0, 10), ("r7", 0, 4), ("r13", +1, 12), ("r7", +1, 6),
                   ("r13", 0, 11), ("r7", 0, 5), ("bell", 0, 2, 0)]),
    # half 1, ring (1,r)
    (1, (0, 3),   [("bell", 1, 0, 0)]),
    (1, (1, 2),   [("bell", 1, 1, 0)]),
    (1, (4, 5),   [("bell", 1, 2, 0)]),
    (1, (0, 6),   [("r13", 0, 0), ("r7", 0, 0)]),
    (1, (3, 6),   [("r13", 0, 0), ("r7", 0, 0), ("bell", 1, 0, 0)]),
    (1, (1, 7),   [("r13", 0, 1), ("r7", 0, 1)]),
    (1, (2, 7),   [("r13", 0, 1), ("r7", 0, 1), ("bell", 1, 1, 0)]),
    (1, (2, 8),   [("r13", 0, 2), ("r7", 0, 2), ("r13", -1, 0), ("r7", -1, 0)]),
    (1, (1, 8),   [("r13", 0, 2), ("r7", 0, 2), ("r13", -1, 0), ("r7", -1, 0),
                   ("bell", 1, 1, 0)]),
    (1, (7, 8),   [("r13", 0, 1), ("r7", 0, 1), ("r13", 0, 2), ("r7", 0, 2),
                   ("r13", -1, 0), ("r7", -1, 0), ("bell", 1, 1, 0)]),
]


def decomp_rows(l: int, r: int, rows: list[tuple]) -> int:
    acc = 0
    for d in rows:
        if d[0] == "r13":
            acc ^= row13(l, (r + d[1]) % l, d[2])
        elif d[0] == "r7":
            acc ^= row7(l, (r + d[1]) % l, d[2])
        else:
            acc ^= bell(l, d[1], d[2], (r + d[3]) % l)
    return acc


def pair_mask(l: int, beta: int, r: int, pair: tuple[int, int]) -> int:
    p, q = pair
    return (1 << bit_index(l, beta, r, p)) | (1 << bit_index(l, beta, r, q))


# ---------------- probes -------------------------------------------------------------

def probe_c0(l: int) -> tuple[bool, str]:
    zero_ok = all(_xor_all(l, x) == 0 for x in range(l))
    per_ok = all(row7(l, x, j) == row7(l, x, (j + M7) % M13)
                 for x in range(l) for j in range(M13 - M7))
    return zero_ok and per_ok, \
        f"XOR_j row13(x,j) = 0 per slice: {zero_ok}; row7(x, j+7) = row7(x, j): {per_ok}"


def _xor_all(l: int, x: int) -> int:
    acc = 0
    for j in range(M13):
        acc ^= row13(l, x, j)
    return acc


def probe_c1(l: int) -> tuple[bool, str]:
    bad = []
    for r in range(l):
        m0 = row13(l, r, 0) ^ row7(l, r, 0)
        res0 = residues(l, m0, r)
        if not (res0[(0, r % l)] == set() and res0[(0, (r + 1) % l)] == set()
                and res0[(1, r % l)] == {0, 6} and res0[(1, (r - 1) % l)] == set()):
            bad.append(("j=0", l, r, {k: sorted(v) for k, v in res0.items()}))
        m2 = row13(l, r, 2) ^ row7(l, r, 2)
        res2 = residues(l, m2, r)
        if not (res2[(0, r % l)] == set() and res2[(0, (r + 1) % l)] == set()
                and res2[(1, r % l)] == {2, 8} and res2[(1, (r - 1) % l)] == {0, 6}):
            bad.append(("j=2", l, r, {k: sorted(v) for k, v in res2.items()}))
        m11 = row13(l, r, 11) ^ row7(l, r, 5)
        res11 = residues(l, m11, r)
        if not (res11[(0, r % l)] == {5, 11} and all(res11[k] == set() for k in res11
                                                     if k != (0, r % l))):
            bad.append(("{5,11}", l, r, {k: sorted(v) for k, v in res11.items()}))
    return not bad, (f"l=3..8 x all slices; counterexamples: {bad[:3]}" if bad
                     else "j=0 -> {0,6}@(1,r), (1,r-1) empty; j=2 -> {2,8}@(1,r) + "
                          "{0,6}@(1,r-1); row13(r,11)^row7(r,5) = {5,11}@(0,r) only")


def probe_c2(l: int) -> tuple[bool, str]:
    bad = []
    for r in range(l):
        for j in range(M13):
            res = residues(l, row13(l, r, j) ^ row7(l, r, j), r)
            got = (res[(0, r % l)], res[(0, (r + 1) % l)],
                   res[(1, r % l)], res[(1, (r - 1) % l)])
            if got != EXPECTED_TABLE[j]:
                bad.append((l, r, j, tuple(sorted(s) for s in got)))
    return not bad, (f"mismatches (l, r, j, got): {bad[:3]}" if bad
                     else "13-row table (rings (0,r),(0,r+1),(1,r),(1,r-1)) matches, "
                          "l- and r-independent")


def basic_syndrome(l: int, beta: int, i: int, j: int) -> tuple[int, ...]:
    """Full 3l-bit syndrome, components ordered (k, x) with k-major."""
    p = 1 << bit_index(l, beta, i, j)
    out = []
    for k in range(3):
        v = _xor_sset(l, k)
        for x in range(l):
            out.append((p & v[x]).bit_count() & 1)
    return tuple(out)


_SSET_CACHE: dict[tuple[int, int], list[int]] = {}


def _xor_sset(l: int, k: int) -> list[int]:
    key = (l, k)
    if key not in _SSET_CACHE:
        per_x = []
        for x in range(l):
            acc = 0
            for j in SSETS[k]:
                acc ^= row13(l, x, j)
            per_x.append(acc)
        _SSET_CACHE[key] = per_x
    return _SSET_CACHE[key]


def probe_c3(l: int) -> tuple[bool, str]:
    # (a) class partition of the 26 basic syndromes
    cls_ok = True
    for beta in (0, 1):
        groups: dict[tuple[int, ...], list[int]] = {}
        for j in range(M13):
            groups.setdefault(basic_syndrome(l, beta, 0, j), []).append(j)
        got = sorted((frozenset(g) for g in groups.values()), key=min)
        exp = sorted((frozenset(s) for s in EXP_CLS[beta]), key=min)
        cls_ok &= (got == exp)
    # (b) translation covariance: syndrome at ring i = cyclic slot shift by i
    trans_ok = True
    for beta in (0, 1):
        for i in range(l):
            for j in range(M13):
                s_i = basic_syndrome(l, beta, i, j)
                s_0 = basic_syndrome(l, beta, 0, j)
                shifted = tuple(s_0[k * l + (x - i) % l]
                                for k in range(3) for x in range(l))
                trans_ok &= (s_i == shifted)
    # (c) all basic syndromes nonzero
    nonzero = all(any(basic_syndrome(l, beta, 0, j))
                  for beta in (0, 1) for j in range(M13))
    return cls_ok and trans_ok and nonzero, \
        f"class partition = Table III: {cls_ok}; translation covariance: " \
        f"{trans_ok}; all 26 nonzero: {nonzero}"


def within_class_pairs() -> set[tuple[int, frozenset]]:
    out = set()
    for beta in (0, 1):
        for cls in EXP_CLS[beta]:
            js = sorted(cls)
            for a in range(len(js)):
                for b in range(a + 1, len(js)):
                    out.add((beta, frozenset((js[a], js[b]))))
    return out


def probe_c4(l: int) -> tuple[bool, str]:
    bad = []
    for r in range(l):
        for (beta, pair, rows) in DECOMP20:
            got = decomp_rows(l, r, rows)
            if got != pair_mask(l, beta, r, pair):
                res = residues(l, got, r)
                bad.append((l, r, beta, pair, {k: sorted(v) for k, v in res.items()}))
    covered = {(beta, frozenset(pair)) for (beta, pair, _rows) in DECOMP20}
    complete = covered == within_class_pairs() and len(DECOMP20) == 20
    return (not bad) and complete, \
        (f"counterexamples (l, r, beta, pair, got): {bad[:3]}" if bad else
         f"20/20 identities hold; decomposed pairs == within-class pairs: {complete}")


def probe_c5(l: int) -> tuple[bool, str]:
    g2 = [row7(l, x, j) for x in range(l) for j in range(M7)] + \
         [bell(l, beta, u, x) for beta in (0, 1) for u in range(3) for x in range(l)]
    h13 = [row13(l, x, j) for x in range(l) for j in range(M13)]
    n = 26 * l
    rk_g2 = rank_gf2(g2, n)
    rk_h13 = rank_gf2(h13, n)
    basis, piv = gf2_rref(g2 + h13, n)
    rk_w2 = len(piv)
    exp_w2 = 21 * l - (4 if l % 5 == 0 else 0)  # = 24l - dim I2, dim I2 = 3l (+4 at 5|l)
    ranks_ok = (rk_g2 == 12 * l and rk_h13 == 12 * l and rk_w2 == exp_w2)
    member_ok = True
    for r in range(l):
        for (beta, pair, _rows) in DECOMP20:
            if not in_span(pair_mask(l, beta, r, pair), basis, piv):
                member_ok = False
    return ranks_ok and member_ok, \
        f"rank G2 = {rk_g2} (12l), rank H13 = {rk_h13} (12l), dim W2 = {rk_w2} " \
        f"(21l, -4 at 5|l: expected {exp_w2}); all 20l pair vectors in " \
        f"rowspace(G2)+rowspace(H13): {member_ok}"


def classify_combo(l: int, r: int) -> tuple[dict, dict, int]:
    """Classify all (j13, j7) sums at slice r: singles (total weight 2),
    doubles (total weight 4, two pairs), and the number of messy combos."""
    singles: dict = {}
    doubles: dict = {}
    n_messy = 0
    for j13 in range(M13):
        for j7 in range(M7):
            res = residues(l, row13(l, r, j13) ^ row7(l, r, j7), r)
            weights = {k: len(v) for k, v in res.items()}
            if max(weights.values()) >= 3:
                n_messy += 1
                continue
            total = sum(weights.values())
            if total == 2:
                ring = next(k for k in res if res[k])
                singles[(j13, j7)] = (ring, frozenset(res[ring]))
            elif total == 4:
                doubles[(j13, j7)] = {k: frozenset(v) for k, v in res.items() if v}
            else:
                n_messy += 1  # total 0 cannot occur (row13 != row7 always); defensive
    return singles, doubles, n_messy


def probe_c6(l: int) -> tuple[bool, str]:
    # expectation, ring offsets relative to the atom's slice r
    exp_single_off = {(0, 0): ((1, 0), frozenset({0, 6})),
                      (1, 1): ((1, 0), frozenset({1, 7})),
                      (11, 5): ((0, 0), frozenset({5, 11})),
                      (12, 6): ((0, 0), frozenset({6, 12}))}
    exp_double_off = {(2, 2): {(1, 0): frozenset({2, 8}), (1, -1): frozenset({0, 6})},
                      (10, 4): {(0, 0): frozenset({4, 10}), (0, 1): frozenset({6, 12})}}
    singles_ok = doubles_ok = per_r_ok = spill_ok = True
    n_messy_total = 0
    for r in range(l):
        singles, doubles, n_messy = classify_combo(l, r)
        n_messy_total += n_messy
        exp_singles = {k: ((b, (r + o) % l), fs)
                       for k, ((b, o), fs) in exp_single_off.items()}
        exp_doubles = {k: {(b, (r + o) % l): fs for ((b, o), fs) in d.items()}
                       for k, d in exp_double_off.items()}
        singles_ok &= (singles == exp_singles)
        doubles_ok &= (doubles == exp_doubles)
        per_r_ok &= (n_messy == 13 * M7 - 6)
    # spill structure: (2,2) spill = the (0,0) atom at slice r-1; (10,4) spill = the
    # (12,6) atom at slice r+1
    for r in range(l):
        res22 = residues(l, row13(l, r, 2) ^ row7(l, r, 2), r)
        atom0 = residues(l, row13(l, (r - 1) % l, 0) ^ row7(l, (r - 1) % l, 0), r)
        spill_ok &= (res22[(1, (r - 1) % l)] == atom0[(1, (r - 1) % l)] == {0, 6})
        res104 = residues(l, row13(l, r, 10) ^ row7(l, r, 4), r)
        atom6 = residues(l, row13(l, (r + 1) % l, 12) ^ row7(l, (r + 1) % l, 6), r)
        spill_ok &= (res104[(0, (r + 1) % l)] == atom6[(0, (r + 1) % l)] == {6, 12})
    ok = singles_ok and doubles_ok and per_r_ok and spill_ok
    return ok, \
        f"clean singles (j13,j7) = {sorted(exp_single_off)} with pairs " \
        f"{{j,j+6}} resp {{c,c+6}}: {singles_ok}; clean doubles = {sorted(exp_double_off)}: " \
        f"{doubles_ok}; messy = 85 per slice: {per_r_ok}; spills are the neighbor-slice " \
        f"atoms: {spill_ok}; messy combos total {n_messy_total} = 85 x l"


# ---------------- main ----------------------------------------------------------------

def main() -> int:
    print("verify_step2_cancellation.py — cancellation residuals + 20 class-pair "
          "decompositions for the same-class pairs of Lemma 11 (iii) (Appendix C.3)")
    print("conventions: bit (beta,i,j) <-> beta*13l+13i+j; row13: {j,j+3}@(0,x), "
          "{j+2,j+4}@(0,x+1), {j,j-3}@(1,x), {j-2,j-4}@(1,x-1); row7: same pattern, "
          "positions mod 7 then +C_beta, C=(0,6); Bell u: beta0 {7,8},{9,12},{10,11}, "
          f"beta1 {{0,3}},{{1,2}},{{4,5}}; l = {LVALS}")
    print("indices: all 0-based paper-faithful; generator k in C3 is 0-based "
          "(script S_0,S_1,S_2 = the paper's Omega_0,Omega_1,Omega_2)")
    print()

    # C0
    for l in LVALS:
        ok0, det0 = probe_c0(l)
        check(f"C0  slice relations + row7 periodicity, l={l}", ok0, det0)

    # C1
    c1_all = True
    det1s = []
    for l in LVALS:
        ok1, det1 = probe_c1(l)
        c1_all &= ok1
        det1s.append(f"l={l}: {det1}")
    check("C1  anchors: j=0 -> {0,6}@(1,r) with (1,r-1) empty; j=2 -> {2,8}@(1,r) + "
          "{0,6}@(1,r-1); row13(r,11)^row7(r,5) = {5,11}@(0,r) (l=3..8, all r)",
          c1_all, " | ".join(det1s))

    # C2
    c2_all = True
    det2s = []
    for l in LVALS:
        ok2, det2 = probe_c2(l)
        c2_all &= ok2
        det2s.append(f"l={l}: {det2}")
    check("C2  per-j residue table over ALL j in Z_13 equals the frozen table R "
          "(rings (0,r),(0,r+1),(1,r),(1,r-1)); clean only for j in {0,1,2}",
          c2_all, " | ".join(det2s))

    # C3
    c3_all = True
    det3s = []
    for l in LVALS:
        ok3, det3 = probe_c3(l)
        c3_all &= ok3
        det3s.append(f"l={l}: {det3}")
    check("C3  26 basic syndromes: class partition = Table III, translation "
          "covariance, all nonzero (l=3..8)", c3_all, " | ".join(det3s))

    # C4
    c4_all = True
    det4s = []
    for l in LVALS:
        ok4, det4 = probe_c4(l)
        c4_all &= ok4
        det4s.append(f"l={l}: {det4}")
    check("C4  all 20 class-pair decompositions (table D) hold as full-vector "
          "identities and cover exactly the 20 within-class pairs (l=3..8, all r)",
          c4_all, " | ".join(det4s))

    # C5
    c5_all = True
    det5s = []
    for l in LVALS:
        ok5, det5 = probe_c5(l)
        c5_all &= ok5
        det5s.append(f"l={l}: {det5}")
    check("C5  rowspace membership: rank G2 = 12l, rank H13 = 12l, dim W2 = 21l "
          "(-4 at l=5); every pair vector in rowspace(G2)+rowspace(H13)",
          c5_all, " | ".join(det5s))

    # C6
    c6_all = True
    det6s = []
    for l in LVALS:
        ok6, det6 = probe_c6(l)
        c6_all &= ok6
        det6s.append(f"l={l}: {det6}")
    check("C6  atomic-rule exhaustiveness over all (j13, j7) in Z_13 x Z_7: exactly "
          "the six difference-6 atoms (j,j) j in {0,1,2} and (c+6,c) c in {4,5,6} "
          "are clean; spills = neighbor-slice atoms", c6_all, " | ".join(det6s))

    # ---------------- machine-readable tables ----------------
    print()
    print("=== R: per-j residue table of row13(r,j) ^ row7(r,j); ring-relative "
          "positions; rings in order (0,r), (0,r+1), (1,r), (1,r-1) ===")
    print("=== verified identical for l = 3..8 and every slice r (probe C2) ===")
    for j in range(M13):
        t = EXPECTED_TABLE[j]
        print(f"R|j={j}|" + "|".join(fmt_set(s) for s in t))
    print("R|summary|clean only for j in {0,1,2}: j=0 -> {0,6}@(1,r); j=1 -> {1,7}@(1,r); "
          "j=2 -> {2,8}@(1,r) + {0,6}@(1,r-1); every other j has residue weight >= 3 "
          "on some touched ring")

    print()
    print("=== A: the six clean atoms (j13, j7) -> residue pairs (probe C6) ===")
    atoms = [((0, 0), "(1,r):{0,6}"),
             ((1, 1), "(1,r):{1,7}"),
             ((2, 2), "(1,r):{2,8} + (1,r-1):{0,6} [= j=0 atom at slice r-1]"),
             ((10, 4), "(0,r):{4,10} + (0,r+1):{6,12} [= c=6 atom at slice r+1]"),
             ((11, 5), "(0,r):{5,11}"),
             ((12, 6), "(0,r):{6,12}")]
    for (jd, jc), desc in atoms:
        print(f"A|(j13,j7)=({jd},{jc})|residue|{desc}")
    print("A|summary|rule A (half 1): row13(r,j)^row7(r,j) = {j,j+6}@(1,r) for j in "
          "{0,1} (+ spill {0,6}@(1,r-1) at j=2); rule B (half 0): "
          "row13(r,c+6)^row7(r,c) = {c,c+6}@(0,r) for c in {5,6} (+ spill {6,12}@"
          "(0,r+1) at c=4); all pairs at distance C1-C0 = 6; the other 85 x l "
          "combinations (j13, j7) have residue weight >= 3 somewhere")

    print()
    print("=== D: the 20 class-pair decompositions (probe C4); rows relative to the "
          "pair's slice r ===")
    for (beta, pair, rows) in DECOMP20:
        parts = []
        for d in rows:
            if d[0] == "r13":
                off = "" if d[1] == 0 else f"{d[1]:+d}"
                parts.append(f"row13(r{off},{d[2]})")
            elif d[0] == "r7":
                off = "" if d[1] == 0 else f"{d[1]:+d}"
                parts.append(f"row7(r{off},{d[2]})")
            else:
                off = "" if d[3] == 0 else f"{d[3]:+d}"
                parts.append(f"Bell({d[1]},{d[2]};r{off})")
        print(f"D|beta={beta}|pair=({pair[0]},{pair[1]})|" + " + ".join(parts))

    print()
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "verify_step2_cancellation_output.txt")
    with open(out, "w", encoding="utf-8") as f:
        sys_stdout = sys.stdout
        sys.stdout = f  # type: ignore[assignment]
        try:
            code = main()
        finally:
            sys.stdout = sys_stdout
    print(open(out, encoding="utf-8").read(), end="")
    sys.exit(code)
