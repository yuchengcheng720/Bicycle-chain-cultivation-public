"""Importable construction for the transposed-grid (batched) code-switching family.

Built on the repository's bc_algebra package (bc_code.check_terms for the check rows,
gf2 for the linear algebra).

Bit layout: bits (b1, b2, j) with b1 ranging over the 2*l1 ring positions of
BC(l1, m), b2 over the 2*l2 ring positions of BC(l2, m), and j in Z_m. Old code
C1 = 2*l2 blocks of BC(l1, m) (one column per b2, acting on b1); new code
C2 = 2*l1 blocks of BC(l2, m) (one row per b1, acting on b2). Realignment sigma
(the variable k): the new code's intra-ring coordinate j' sits at physical
j = sigma*j' (mod m); the old code is unchanged; sigma = 1 is the grid without
realignment.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # <group> -> circuit_level -> verification -> repo root
BC_ALG = ROOT / "bc_algebra"
if str(BC_ALG) not in sys.path:
    sys.path.insert(0, str(BC_ALG))
import bc_code as bc  # noqa: E402
import gf2  # noqa: E402

OUT = HERE / "out"


def build(m: int, l1: int, l2: int, k: int = 1, with_S: bool = True) -> dict:
    """Return dict with H1, H2 (binary check matrices, rows = check_terms per block),
    R (ring matrix, row index b1*N2+b2), S (rref basis of S1 cap S2 by method A:
    the first half of the left nullspace of [H1;H2] times H1), qi, n, N1, N2,
    m, l1, l2, k."""
    N1, N2 = 2 * l1, 2 * l2
    n = N1 * N2 * m

    def qi(b1, b2, j):
        return (b1 * N2 + b2) * m + j % m

    def blocks(l, outer, code2):
        rows = []
        for o in range(outer):
            for terms in bc.check_terms(l, m):
                v = np.zeros(n, np.uint8)
                for x in terms:
                    b, rest = divmod(x, l * m)
                    i, j = divmod(rest, m)
                    ring = b * l + i
                    v[qi(o, ring, k * j) if code2 else qi(ring, o, j)] ^= 1
                rows.append(v)
        return np.array(rows, np.uint8)

    H1 = blocks(l1, N2, False)
    H2 = blocks(l2, N1, True)
    R = np.zeros((N1 * N2, n), np.uint8)
    for b1 in range(N1):
        for b2 in range(N2):
            R[b1 * N2 + b2, [qi(b1, b2, j) for j in range(m)]] = 1
    d = dict(H1=H1, H2=H2, R=R, qi=qi, n=n, N1=N1, N2=N2, m=m, l1=l1, l2=l2, k=k)
    if with_S:
        d["S"] = intersection_leftnull(H1, H2)
    return d


def intersection_leftnull(H1, H2):
    """Method A: solutions (x, y) of x*H1 = y*H2 are the left nullspace of [H1;H2];
    S = rref(x*H1)."""
    Nn = gf2.left_nullspace(np.vstack([H1, H2]))
    return gf2.rref((Nn[:, :H1.shape[0]].astype(np.int64) @ H1 % 2).astype(np.uint8))[0]


def intersection_dual(H1, H2):
    """Method B (independent construction): S1 cap S2 = (S1^perp + S2^perp)^perp
    = nullspace([ker H1; ker H2])."""
    K = np.vstack([gf2.nullspace(H1), gf2.nullspace(H2)])
    return gf2.rref(gf2.nullspace(K))[0]


def center(H1, H2):
    """Center of the gauge group Z(G) = V cap V^perp with V = rowspace([H1;H2]).
    Return (rank V, rref basis of Z)."""
    V = gf2.rref(np.vstack([H1, H2]))[0]
    Vp = gf2.nullspace(V)
    Nn = gf2.left_nullspace(np.vstack([V, Vp]))
    Zc = gf2.rref((Nn[:, :len(V)].astype(np.int64) @ V % 2).astype(np.uint8))[0]
    return len(V), Zc


def same_rowspace(A, B) -> bool:
    ra, rb = gf2.rank(A), gf2.rank(B)
    return ra == rb == gf2.rank(np.vstack([A, B]))


def out_path(name: str) -> Path:
    """out/<name> under this directory; refuse to overwrite an existing file."""
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite existing output {p}")
    return p


def dump(name: str, obj) -> Path:
    p = out_path(name)
    obj = dict(obj)
    obj.setdefault("script", os.path.basename(sys.argv[0]))
    obj.setdefault("argv", sys.argv[1:])
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return p
