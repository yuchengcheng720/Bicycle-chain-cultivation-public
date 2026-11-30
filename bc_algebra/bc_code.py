"""Bicycle-chain code BC(l, m) and the co-oriented Steane block layout (module defaults: BC(3,7) = [[42,6,6]];
callers pass l and m explicitly, e.g. switching uses BC(3,7), BC(5,7) and BC(5,13)).

Conventions (same as the paper):
  a = 1 + y^3 + x y^2 + x y^4 (x exponent mod l, y exponent mod m), b = a^dagger, H_X = H_Z = [A | A^T].
  Data qubit (beta, i, j) -> beta*l*m + i*m + j (beta: half-block, i in Z_l, j in Z_m).
  Row (i0, j0) of A is supported on {(i0+dx, j0+dy)}; row (i0, j0) of A^T on {(i0-dx, j0-dy)}.
  Ring d = (beta, i): the m qubits (beta, i, 0..m-1); X-ring / Z-ring = all-X / all-Z on the ring, i.e. the 2l pairs of logical operators of the BC code.

Co-oriented Steane block: one [[7,1,3]] on each ring; the stabilizer is the [7,3,4] simplex code spanned by the
7 cyclic shifts of the support {0,2,3,4} (= a at l=1, i.e. 1+y^2+y^3+y^4), X and Z on the same support; logical X-bar/Z-bar = all-X/all-Z on the ring. All blocks share one orientation
(no beta=1 mirror).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import gf2

A_MONOMIALS = [(0, 0), (0, 3), (1, 2), (1, 4)]   # (dx, dy) of a = 1 + y^3 + x y^2 + x y^4
STEANE_SUPPORT = [0, 2, 3, 4]                    # a|_{l=1} = 1 + y^2 + y^3 + y^4

BC_L = 3
BC_M = 7


def qidx(beta: int, i: int, j: int, l: int, m: int) -> int:
    return beta * l * m + i * m + j


def check_matrix(l: int = BC_L, m: int = BC_M) -> np.ndarray:
    """H = [A | A^T], shape (l*m, 2*l*m); row index = i0*m + j0."""
    H = np.zeros((l * m, 2 * l * m), np.uint8)
    for r, terms in enumerate(check_terms(l, m)):
        for q in terms:
            H[r, q] ^= 1
    return H


def check_terms(l: int = BC_L, m: int = BC_M) -> list[list[int]]:
    """Each row touches 8 data qubits in a fixed "term" order (4 A terms, then 4 A^T terms).

    For a fixed term index t, row -> qubit is a translation (injective), so "layer-t CNOTs = term t of every row" is a valid
    8-coloring of the Tanner graph, with 8 CNOT layers per subround.
    """
    out = []
    for i0 in range(l):
        for j0 in range(m):
            terms = [qidx(0, (i0 + dx) % l, (j0 + dy) % m, l, m) for dx, dy in A_MONOMIALS]
            terms += [qidx(1, (i0 - dx) % l, (j0 - dy) % m, l, m) for dx, dy in A_MONOMIALS]
            out.append(terms)
    return out


def rings(l: int = BC_L) -> list[tuple[int, int]]:
    """Ring (= Steane block) order: (0,0),(0,1),..,(0,l-1),(1,0),..,(1,l-1). Observable numbering follows this order."""
    return [(beta, i) for beta in range(2) for i in range(l)]


def ring_qubits(d: tuple[int, int], l: int = BC_L, m: int = BC_M) -> list[int]:
    beta, i = d
    return [qidx(beta, i, j, l, m) for j in range(m)]


def ring_matrix(l: int = BC_L, m: int = BC_M) -> np.ndarray:
    R = np.zeros((2 * l, 2 * l * m), np.uint8)
    for k, d in enumerate(rings(l)):
        R[k, ring_qubits(d, l, m)] = 1
    return R


def steane_generators() -> np.ndarray:
    """Three independent stabilizer generators of the co-oriented Steane block (RREF of the 7 cyclic shifts), shared by X and Z."""
    rows = np.zeros((7, 7), np.uint8)
    for s in range(7):
        rows[s, [(j + s) % 7 for j in STEANE_SUPPORT]] = 1
    R, _ = gf2.rref(rows)
    assert R.shape == (3, 7)
    return R


def steane_stabilizer_vectors(l: int = BC_L, m: int = BC_M) -> np.ndarray:
    """Steane generators of all blocks embedded into n qubits (X and Z on the same support); shape (3*2l, n)."""
    assert m == 7, "co-oriented Steane blocks fill rings of length exactly 7"
    g = steane_generators()
    rows = []
    for d in rings(l):
        qs = ring_qubits(d, l, m)
        for row in g:
            v = np.zeros(2 * l * m, np.uint8)
            v[[qs[j] for j in np.nonzero(row)[0]]] = 1
            rows.append(v)
    return np.array(rows, np.uint8)


@dataclass
class CodeCheck:
    l: int
    m: int
    n: int
    k: int
    checks_commute: bool      # H H^T = 0 (self-dual CSS, X checks commute with Z checks)
    rings_commute: bool       # every ring commutes with all checks (H R^T = 0)
    rings_nontrivial: bool    # rings are not in the stabilizer row space
    rings_independent: bool   # rings pairwise independent modulo the stabilizer, and X_d · Z_d' = delta_{dd'} (2l logical pairs)
    all_rows_weight8: bool


def machine_check(l: int = BC_L, m: int = BC_M) -> CodeCheck:
    H = check_matrix(l, m)
    n = H.shape[1]
    rH = gf2.rank(H)
    R = ring_matrix(l, m)
    commute = not np.any((H.astype(int) @ H.T.astype(int)) % 2)
    rings_commute = not np.any((H.astype(int) @ R.T.astype(int)) % 2)
    rings_nontrivial = all(not gf2.in_rowspace(r, H) for r in R)
    pairing = (R.astype(int) @ R.T.astype(int)) % 2
    indep = gf2.rank(np.vstack([H, R])) == rH + len(R) and np.array_equal(pairing, np.eye(len(R), dtype=int))
    return CodeCheck(l, m, n, n - 2 * rH, bool(commute), bool(rings_commute), bool(rings_nontrivial),
                     bool(indep), bool(np.all(H.sum(1) == 8)))


def code_distance_certificate(l: int = BC_L, m: int = BC_M, max_weight: int = 5) -> dict:
    """Small certificate: enumerate all qubit subsets of weight <= max_weight and confirm that none is "in ker H but not in rowspace H"
    (i.e. no nontrivial logical of weight <= max_weight), and exhibit a nontrivial logical witness of weight max_weight+1.
    H_X = H_Z, so X distance = Z distance = code distance. Returns dict(lower, upper, witness, ...)."""
    from itertools import combinations

    H = check_matrix(l, m)
    n = H.shape[1]
    col = [int("".join(map(str, H[:, q][::-1])), 2) for q in range(n)]   # each column's syndrome packed into an int
    RH, piv = gf2.rref(H)

    def nontrivial(qs) -> bool:
        v = np.zeros(n, np.uint8)
        v[list(qs)] = 1
        return not gf2.in_rowspace(v, RH)

    n_kernel = {}
    for w in range(1, max_weight + 1):
        cnt = 0
        for qs in combinations(range(n), w):
            s = 0
            for q in qs:
                s ^= col[q]
            if s == 0:
                cnt += 1
                if nontrivial(qs):
                    return dict(lower=None, upper=w, witness=list(qs), kernel_vectors=n_kernel)
        n_kernel[w] = cnt
    # Witness: a logical of weight max_weight+1. First try non-ring candidates: the first nontrivial vector among all kernel vectors of weight w+1.
    w = max_weight + 1
    for qs in combinations(range(n), w):
        s = 0
        for q in qs:
            s ^= col[q]
        if s == 0 and nontrivial(qs):
            return dict(lower=w, upper=w, witness=list(qs), kernel_vectors_by_weight=n_kernel)
    return dict(lower=w + 1, upper=None, witness=None, kernel_vectors_by_weight=n_kernel)
