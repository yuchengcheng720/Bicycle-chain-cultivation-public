"""Small GF(2) linear-algebra helpers (dense numpy uint8, sizes <= a few hundred)."""
from __future__ import annotations

import numpy as np


def rref(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Row-reduced echelon form over GF(2). Returns (R, pivot_columns)."""
    R = (np.array(M, dtype=np.uint8) & 1).copy()
    rows, cols = R.shape
    pivots: list[int] = []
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
        others = np.nonzero(R[:, c])[0]
        others = others[others != r]
        R[others] ^= R[r]
        pivots.append(c)
        r += 1
    return R[:r], pivots


def rank(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    return len(rref(M)[1])


def nullspace(M: np.ndarray) -> np.ndarray:
    """Basis (rows) of {x : M x = 0}."""
    M = np.array(M, dtype=np.uint8) & 1
    n = M.shape[1]
    R, piv = rref(M) if M.shape[0] else (np.zeros((0, n), np.uint8), [])
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        x = np.zeros(n, np.uint8)
        x[f] = 1
        for i, pc in enumerate(piv):
            x[pc] = R[i, f]
        basis.append(x)
    return np.array(basis, dtype=np.uint8).reshape(len(basis), n)


def left_nullspace(M: np.ndarray) -> np.ndarray:
    """Basis (rows) of {y : y M = 0}."""
    return nullspace(np.array(M, dtype=np.uint8).T)


def in_rowspace(v: np.ndarray, M: np.ndarray) -> bool:
    return rank(np.vstack([M, v[None, :]])) == rank(M)


def solve_left(M: np.ndarray, t: np.ndarray) -> np.ndarray | None:
    """Find y with y M = t (mod 2), or None."""
    M = np.array(M, dtype=np.uint8) & 1
    aug = np.hstack([M.T, t.reshape(-1, 1).astype(np.uint8)])
    R, piv = rref(aug)
    ncol = M.shape[0]
    if ncol in piv:
        return None
    y = np.zeros(ncol, np.uint8)
    for i, pc in enumerate(piv):
        y[pc] = R[i, -1]
    assert np.array_equal((y @ M) % 2, t % 2)
    return y
