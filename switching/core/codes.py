"""BC(ℓ,m) geometry wrapper: check matrix, schedule terms, rings, and the Steane loading orientation (ℓ and m
passed explicitly).

The second-switch embedding j ↦ S_β·j + C_β and the Bell pairing are left to route 2.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ALG = Path(__file__).resolve().parents[2] / "bc_algebra"
if str(_ALG) not in sys.path:
    sys.path.insert(0, str(_ALG))

import gf2  # noqa: E402
import bc_code  # noqa: E402

# Depth-8 interleaved schedule (arXiv:2606.25011 table II, A1..A4 = xy^4, xy^2, y^3, 1, B_i = A_i^dagger);
# term indices see bc_code.check_terms. Each layer takes term SCHED_X[t] on the X ancillas and term SCHED_Z[t]
# on the Z ancillas; the two always fall in different halves (L/R), so each data bit gets at most one CX per
# layer.
SCHED_X = [3, 7, 2, 6, 5, 1, 4, 0]   # X ancilla c as control: L A1, R B1, L A2, R B2, R B3, L A3, R B4, L A4
SCHED_Z = [4, 0, 5, 2, 1, 6, 3, 7]   # Z ancilla c as target: R A4^T, L B4^T, R A3^T, L B2^T, L B3^T, R A2^T, L B1^T, R A1^T


@dataclass
class BCCode:
    """BC(ℓ,m): n = 2ℓm data bits (in-code index qidx(β,i,j)), ℓm X checks and ℓm Z checks (same support H = [A|Aᵀ])."""
    l: int
    m: int
    H: np.ndarray = field(init=False, repr=False)
    terms: list = field(init=False, repr=False)

    def __post_init__(self):
        self.H = bc_code.check_matrix(self.l, self.m)
        self.terms = bc_code.check_terms(self.l, self.m)

    @property
    def n(self) -> int:
        return 2 * self.l * self.m

    @property
    def nchk(self) -> int:
        return self.H.shape[0]

    @property
    def k(self) -> int:
        return self.n - 2 * gf2.rank(self.H)

    @property
    def name(self) -> str:
        return f"BC({self.l},{self.m})"

    def rings(self) -> list[tuple[int, int]]:
        """Rings (= Steane blocks) in order (0,0)..(0,ℓ-1),(1,0)..(1,ℓ-1); observable numbering follows this order."""
        return bc_code.rings(self.l)

    def ring_qubits(self, d) -> list[int]:
        return bc_code.ring_qubits(d, self.l, self.m)

    def check_support(self, c: int) -> list[int]:
        return [int(q) for q in np.nonzero(self.H[c])[0]]

    # -- Steane loading (m = 7: same-orientation Steane blocks fill a whole ring, s = (1,1), no mirroring) --------------
    @staticmethod
    def steane_generators() -> np.ndarray:
        return bc_code.steane_generators()

    def steane_stabilizer_vectors(self) -> np.ndarray:
        return bc_code.steane_stabilizer_vectors(self.l, self.m)


# -- Second switch: BC(ℓ,7) → BC(ℓ,13) embedding and Bell pairing (ℓ passed explicitly) ---------------
M7, M13 = 7, 13
# embedding j ↦ S_β·j + C_β (mod 13). Together with BELL_PAIRS it is the only choice with d_switch >= 3 in the
# exhaustive search of paper App. C 4 (at ℓ = 3, over the embeddings j ↦ ±j + C_β with the sign chosen per
# half and C_0 = 0, and over all pairings of the fresh positions, the same on every ring)
S_EMB = (1, 1)
C_EMB = (0, 6)
BELL_PAIRS = {0: ((7, 8), (9, 12), (10, 11)),   # Bell pairs on the free positions of each β half-ring (absolute in-ring positions; first bit a via RX, second bit b via R)
              1: ((0, 3), (1, 2), (4, 5))}


def embedding(l: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """BC(ℓ,7) in-code bit index → BC(ℓ,13) in-code bit index (cols, length 14ℓ) and the 6ℓ Bell pairs (a, b)
    (BC13 in-code indices)."""
    cols = np.zeros(2 * l * M7, int)
    pairs = []
    for beta in range(2):
        for i in range(l):
            for j in range(M7):
                cols[beta * l * M7 + i * M7 + j] = beta * l * M13 + i * M13 + (S_EMB[beta] * j + C_EMB[beta]) % M13
            base = beta * l * M13 + i * M13
            pairs += [(base + u, base + v) for u, v in BELL_PAIRS[beta]]
    return cols, pairs


def embedded_G2_H13(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three interface-algebra pieces (X/Z same support): H7 embedded into BC13 coordinates (7ℓ × 26ℓ),
    the Bell ZZ/XX rows (6ℓ × 26ℓ), H13 (13ℓ × 26ℓ)."""
    n13 = 2 * l * M13
    cols, pairs = embedding(l)
    H7 = bc_code.check_matrix(l, M7)
    H7e = np.zeros((H7.shape[0], n13), np.uint8)
    H7e[:, cols] = H7
    B = np.zeros((len(pairs), n13), np.uint8)
    for r, (a, b) in enumerate(pairs):
        B[r, a] = B[r, b] = 1
    return H7e, B, bc_code.check_matrix(l, M13)
