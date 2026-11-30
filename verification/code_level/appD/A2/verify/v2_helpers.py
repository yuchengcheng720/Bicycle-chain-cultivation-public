"""Dense helpers for BC(1,7) (n = 14): code basis in the ring-operator basis, single-qubit application."""
import itertools
import numpy as np
from common import check_matrix, ring_matrix, row_basis, X, Z

n = 14
N = 1 << n


def _ints(rows):
    return [int("".join(str(int(b)) for b in row[::-1]), 2) for row in rows]


def code_basis_bc17():
    Hm = check_matrix(1, 7)
    C = np.zeros(1, dtype=np.int64)
    for g in _ints(row_basis(Hm)):
        C = np.concatenate([C, C ^ np.int64(g)])
    rint = _ints(ring_matrix(1, 7))
    out = []
    for xb in itertools.product((0, 1), repeat=2):
        rx = 0
        for k, b in enumerate(xb):
            if b:
                rx ^= rint[k]
        v = np.zeros(N, complex)
        v[C ^ np.int64(rx)] = 1
        out.append(v / np.linalg.norm(v))
    return out


def apply_1q(v, G, q):
    t = v.reshape([2] * n)
    ax = n - 1 - q
    t = np.moveaxis(np.tensordot(G, t, axes=([1], [ax])), 0, ax)
    return t.reshape(N)


def apply_pauli(v, xv, zv):
    """Applies Z(zv) X(xv) (phase irrelevant for probabilities/fidelities)."""
    for q in np.nonzero(xv)[0]:
        v = apply_1q(v, X, q)
    for q in np.nonzero(zv)[0]:
        v = apply_1q(v, Z, q)
    return v
