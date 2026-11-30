"""Detectors: the first-layer anchor (Steane → BC), between-round differences, and the terminal difference.

First-layer anchor: a basis (RREF rows) of the combinations x of round-1 outcomes for which prod H_c^{x_c}
falls inside the pre-switch stabilizer group rowspace(G).
  ℓ=3: 12 each for X and Z = dim(rowspace G ∩ rowspace H) 9 + check-row redundancy 3. Random checks of round 1
  do not form detectors on their own; they only serve as reference values for the layer-2 differences.
Between-round differences: each check of round r XOR the same check of round r−1 (layer r).
Terminal difference: each check of the noiseless final MPP round XOR the last noisy round (layer R+1). The
interface anchor (BC7+Bell→BC13) is left to route 2.
"""
from __future__ import annotations

import numpy as np

from .codes import gf2
from .timeline import Timeline


def anchor_basis(H: np.ndarray, G: np.ndarray) -> np.ndarray:
    """A basis (rows indexed by check number; RREF) of {x : x H ∈ rowspace(G)}."""
    ns = gf2.left_nullspace(np.vstack([H, G]))
    c = ns[:, : H.shape[0]]
    if len(c) == 0:
        return c
    R, _ = gf2.rref(c)
    return R


round1_detector_basis = anchor_basis


def emit_anchor(tl: Timeline, D: np.ndarray, recs: list[int], layer: int, basis: str) -> None:
    """One detector per row D[i]: XOR {recs[c] : D[i, c] = 1}, coordinates (layer, basis, i)."""
    for i, row in enumerate(D):
        tl.detector([recs[c] for c in np.nonzero(row)[0]], layer, basis, i)


def emit_diff(tl: Timeline, recs: list[int], prev: list[int], layer: int, basis: str) -> None:
    """Per-check difference: recs[c] XOR prev[c], coordinates (layer, basis, c). Shared by the between-round
    and terminal differences."""
    for c in range(len(recs)):
        tl.detector([recs[c], prev[c]], layer, basis, c)


def junction_anchor(l: int) -> np.ndarray:
    """Rows (c | g_H7 | g_Bell) of the second-switch interface anchor I₂ (BC7 + Bell → BC13):
    c·H13 = g_H7·H7-embedded ⊕ g_Bell·B.

    Constructed as the left_nullspace rows whose pivots fall in the c section, with the row-count assertion
    (Lemma 12 of the paper, App. C.3, dim I₂ = 3ℓ + 4·[5∣ℓ]; used in the proof of Theorem 5):
      5∤ℓ: 4ℓ rows (dim I₂ = 3ℓ image directions + ℓ H13-row dependencies); 5∣ℓ: 4ℓ+4 rows (I₂ additionally
      contains four extra elements).
    Route 2 applies the stabilizer-sign feedforward right after the BC7 first round (all BC7 check signs = +1),
    so the BC7 records corresponding to the g_H7 section no longer enter detectors (their post-correction value
    is identically 0); the g_Bell section is the Bell pairs ZZ/XX = +1, also not in detectors. Detectors contain
    only the c-section BC13 first-round records.
    """
    from .codes import embedded_G2_H13
    H7e, B, H13 = embedded_G2_H13(l)
    ns = gf2.left_nullspace(np.vstack([H13, H7e, B]))
    R, piv = gf2.rref(ns)
    J = np.array([row for row, p in zip(R, piv) if p < H13.shape[0]], dtype=np.uint8)
    want = 4 * l + (4 if l % 5 == 0 else 0)
    if J.shape[0] != want:
        raise AssertionError(f"junction anchor has {J.shape[0]} rows != {want} (ℓ={l})")
    return J
