"""Self-contained constructions for the code-level checks of the global double check (App. D).

Conventions follow the paper:
  a = 1 + y^3 + x y^2 + x y^4, b = a^*  (Eq. (1)), H_X = H_Z = (M_a | M_a^T) (Eq. (2)).
  qubit (beta,i,j) -> beta*l*m + i*m + j.  check (r,j0): half 0 at (r+ia, j0+ja), half 1 at (r-ia, j0-ja).
  ring (beta,i) = {(beta,i,j)}.
First switch (App. C.2, Theorem 3): same-orientation loading,
  every ring carries Steane words y^t S, S = {0,2,3,4} (both halves; NOT mirrored).
  G1 = Steane generators, H = BC(l,7) checks, I1 = rowspace(G1) ∩ rowspace(H), W1 = rowspace(G1)+rowspace(H).
Second switch: BC(l,7) embedded ring-wise into BC(l,13) + Bell pairs on fresh positions; embedding
  taken from the repo (switching) -- see embed13() below.
"""
from __future__ import annotations
import numpy as np

A_MON = [(0, 0), (0, 3), (1, 2), (1, 4)]
S_STEANE = [0, 2, 3, 4]


def q(beta, i, j, l, m):
    return beta * l * m + (i % l) * m + (j % m)


def check_matrix(l, m):
    H = np.zeros((l * m, 2 * l * m), np.uint8)
    for r in range(l):
        for j0 in range(m):
            row = r * m + j0
            for dx, dy in A_MON:
                H[row, q(0, r + dx, j0 + dy, l, m)] ^= 1
                H[row, q(1, r - dx, j0 - dy, l, m)] ^= 1
    return H


def steane_G1(l, m=7):
    rows = []
    for beta in range(2):
        for i in range(l):
            for t in range(3):  # y^t S, t=0,1,2 is a basis of the simplex code
                v = np.zeros(2 * l * m, np.uint8)
                for s in S_STEANE:
                    v[q(beta, i, s + t, l, m)] = 1
                rows.append(v)
    return np.array(rows, np.uint8)


def ring_matrix(l, m):
    R = np.zeros((2 * l, 2 * l * m), np.uint8)
    for beta in range(2):
        for i in range(l):
            for j in range(m):
                R[beta * l + i, q(beta, i, j, l, m)] = 1
    return R


def ring_of(l, m):
    return np.array([(k // m) for k in range(2 * l * m)])  # ring index beta*l+i


# ---------------- GF(2) ----------------
def rref(M):
    R = (np.array(M, np.uint8) & 1).copy()
    rows, cols = R.shape
    piv = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(R[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            R[[r, p]] = R[[p, r]]
        o = np.nonzero(R[:, c])[0]
        o = o[o != r]
        R[o] ^= R[r]
        piv.append(c)
        r += 1
    return R[:r], piv


def rank(M):
    M = np.asarray(M)
    return 0 if M.size == 0 else len(rref(M)[1])


def nullspace(M):
    M = np.array(M, np.uint8) & 1
    n = M.shape[1]
    R, piv = rref(M)
    free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        x = np.zeros(n, np.uint8)
        x[f] = 1
        for k, pc in enumerate(piv):
            x[pc] = R[k, f]
        out.append(x)
    return np.array(out, np.uint8).reshape(len(out), n)


def intersect_rowspaces(A, B):
    """Basis of rowspace(A) ∩ rowspace(B)."""
    # x A = y B  <=>  [x y] [A; B] = 0
    M = np.vstack([A, B]).T  # columns = rows of A then B
    N = nullspace(M)  # each n in N: n[:a] A + n[a:] B = 0
    a = A.shape[0]
    V = (N[:, :a].astype(np.int64) @ A.astype(np.int64)) % 2
    V = V.astype(np.uint8)
    if V.size == 0:
        return V.reshape(0, A.shape[1])
    R, _ = rref(V)
    return R


def syndrome_ints(I):
    """per-qubit syndrome as python int bitmask: bit k = <qubit, I_k>."""
    n = I.shape[1]
    out = np.zeros(n, dtype=np.int64)
    for k in range(I.shape[0]):
        out |= (I[k].astype(np.int64) << k)
    return out


# ---------------- second switch (paper l.582-590: (beta,i,j') -> (beta,i,j'+C_beta), C=(0,6)) -------------
C_EMB = (0, 6)
BELL = {0: ((7, 8), (9, 12), (10, 11)), 1: ((0, 3), (1, 2), (4, 5))}


def embed13(l):
    """cols: BC(l,7) qubit -> BC(l,13) qubit; G2 = [embedded H7 rows; Bell rows]; H13."""
    cols = np.zeros(14 * l, int)
    pairs = []
    for beta in range(2):
        for i in range(l):
            for j in range(7):
                cols[q(beta, i, j, l, 7)] = q(beta, i, j + C_EMB[beta], l, 13)
            for a, b in BELL[beta]:
                pairs.append((q(beta, i, a, l, 13), q(beta, i, b, l, 13)))
    n13 = 26 * l
    H7 = check_matrix(l, 7)
    H7e = np.zeros((H7.shape[0], n13), np.uint8)
    H7e[:, cols] = H7
    B = np.zeros((len(pairs), n13), np.uint8)
    for r, (a, b) in enumerate(pairs):
        B[r, a] = B[r, b] = 1
    return cols, np.vstack([H7e, B]), check_matrix(l, 13)
