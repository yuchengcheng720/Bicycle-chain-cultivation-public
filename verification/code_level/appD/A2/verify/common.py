"""Self-contained helpers for the A2 double-check lemmas (BC codes, GF(2), single-qubit gates).

Conventions (match the paper, Eqs. (1) and (2)):
  a = 1 + y^3 + x y^2 + x y^4, b = a(x^-1, y^-1), H_X = H_Z = (M_a | M_a^T).
  qubit (beta, i, j) -> beta*l*m + i*m + j ; ring (beta, i) = {(beta, i, j) : j in Z_m}.
"""
from __future__ import annotations

import numpy as np

A_MONOMIALS = [(0, 0), (0, 3), (1, 2), (1, 4)]


def qidx(beta, i, j, l, m):
    return beta * l * m + i * m + j


def check_matrix(l, m):
    H = np.zeros((l * m, 2 * l * m), np.uint8)
    for i0 in range(l):
        for j0 in range(m):
            r = i0 * m + j0
            for dx, dy in A_MONOMIALS:
                H[r, qidx(0, (i0 + dx) % l, (j0 + dy) % m, l, m)] ^= 1
                H[r, qidx(1, (i0 - dx) % l, (j0 - dy) % m, l, m)] ^= 1
    return H


def rings(l):
    return [(beta, i) for beta in range(2) for i in range(l)]


def ring_matrix(l, m):
    R = np.zeros((2 * l, 2 * l * m), np.uint8)
    for k, (beta, i) in enumerate(rings(l)):
        for j in range(m):
            R[k, qidx(beta, i, j, l, m)] = 1
    return R


# ---------------- GF(2) linear algebra ----------------
def rref(M):
    M = (np.array(M, dtype=np.uint8) & 1).copy()
    rows, cols = M.shape
    piv = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        for rr in range(rows):
            if rr != r and M[rr, c]:
                M[rr] ^= M[r]
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M):
    return rref(M)[0].shape[0]


def row_basis(M):
    return rref(M)[0]


def nullspace(M):
    """Basis of {v : M v = 0} over GF(2)."""
    M = np.array(M, dtype=np.uint8) & 1
    n = M.shape[1]
    R, piv = rref(M)
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(n, np.uint8)
        v[f] = 1
        for k, c in enumerate(piv):
            if R[k, f]:
                v[c] = 1
        basis.append(v)
    return np.array(basis, dtype=np.uint8).reshape(len(basis), n)


def in_rowspace(B_rref, v):
    """B_rref: reduced row basis; returns True if v in rowspace."""
    return rank(np.vstack([B_rref, v])) == B_rref.shape[0]


def solve_combo(B, v):
    """Find coefficient vector c with c @ B = v (mod 2), or None."""
    B = np.array(B, dtype=np.uint8) & 1
    k = B.shape[0]
    aug = np.hstack([B.T, v.reshape(-1, 1)]) & 1  # (n, k+1)
    R, piv = rref(aug)
    if k in piv:
        return None
    c = np.zeros(k, np.uint8)
    for row, col in enumerate(piv):
        c[col] = R[row, k]
    return c


# ---------------- single-qubit gates ----------------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
S = np.diag([1, 1j])
T = np.diag([1, np.exp(1j * np.pi / 4)])
H = (X + Z) / np.sqrt(2)
HXmY = (X - Y) / np.sqrt(2)   # H_{X,-Y}
HXpY = (X + Y) / np.sqrt(2)   # H_{X,+Y}
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def U_axis(phi):
    """cos(phi) X + sin(phi) Y."""
    return np.cos(phi) * X + np.sin(phi) * Y


def kron_all(ms):
    out = np.array([[1.0 + 0j]])
    for m_ in ms:
        out = np.kron(out, m_)
    return out
