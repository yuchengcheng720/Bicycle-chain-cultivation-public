"""One syndrome-measurement round = reset step (RX on X ancillas, R on Z ancillas) + 8 CX layers
(SCHED_X/SCHED_Z interleaved) + measurement step (MX, M).

Measurement and reset are not in the same step (no MR); data qubits idle once in the reset step and once in
the measurement step (the scheduler adds the DEP1 automatically). The reset and measurement steps expose
parallel slots: the caller passes fill(step) callbacks to insert operations into the same step that do not
conflict with this round (route 1 needs none — the DEP1 wait step after the input is itself the round-1 reset
step; route 2's Bell-qubit RX/R and Bell CX go through them).
Per-step parallel slot step_slot (used by route 2's cat-state check CATM3_Z): step_slot(i) returns the fill or
None for step i (0 = reset step, 1..8 = the i-th CX-layer step, 9 = measurement step), registered after
reset_slot / measure_slot. Purpose: the cat-state preparation (R/RX/CX) inside the CX layers 4–8 of the BC7
round, and the merged CX / MZ / root MX inside the BC13 round-1 CX steps and measurement step. Given
slot_qubits, operations registered by step_slot may touch only those qubits (out of bounds is a ValueError);
this round's own data and ancilla qubits are protected by Timeline's synchronous conflict checks. Noise and
idling are still added automatically by Timeline per rules 1–6 (idle noise only for prepared, unmeasured
qubits). Without step_slot every step's registration is byte-identical to the plain round (route 1 unchanged).
"""
from __future__ import annotations

from dataclasses import dataclass

from .codes import SCHED_X, SCHED_Z, BCCode
from .timeline import Timeline


@dataclass
class SyndromeLayout:
    """Code + physical qubit assignment: data[q] = the physical number of the code's q-th data bit;
    xanc[c]/zanc[c] = the ancilla of the c-th X/Z check."""
    code: BCCode
    data: list[int]
    xanc: list[int]
    zanc: list[int]

    def phys(self, qs) -> list[int]:
        return [self.data[q] for q in qs]


def _guarded(fill, allowed):
    """Wrap a fill so that the operations it registers may touch only qubits in allowed."""
    if fill is None or allowed is None:
        return fill

    def g(s):
        before = s.touched
        fill(s)
        extra = s.touched - before
        if not extra <= allowed:
            raise ValueError(f"parallel slot touched qubits outside the allowed set {sorted(extra - allowed)[:10]}")
    return g


def syndrome_round(tl: Timeline, lay: SyndromeLayout, reset_slot=None, measure_slot=None, step_slot=None,
                   slot_qubits=None) -> dict:
    """Emit one round on tl (10 steps in total). Returns {"X": X-check measurement records, "Z": Z-check
    measurement records} (indexed by check number). step_slot(i): extra parallel slot of step i (0 reset,
    1..8 CX, 9 measurement) or None; slot_qubits: the only qubits step_slot may touch."""
    terms, nchk = lay.code.terms, lay.code.nchk
    allowed = None if slot_qubits is None else frozenset(int(q) for q in slot_qubits)

    def slot(i):
        return None if step_slot is None else _guarded(step_slot(i), allowed)

    def _reset(s):
        s.reset("X", lay.xanc)
        s.reset("Z", lay.zanc)

    tl.run_step(_reset, reset_slot, slot(0))
    for t in range(8):
        prs = [(lay.xanc[c], lay.data[terms[c][SCHED_X[t]]]) for c in range(nchk)]
        prs += [(lay.data[terms[c][SCHED_Z[t]]], lay.zanc[c]) for c in range(nchk)]
        tl.run_step(lambda s, prs=prs: s.cx(prs), slot(t + 1))
    out = {}

    def _meas(s):
        out["X"] = s.measure("X", lay.xanc)
        out["Z"] = s.measure("Z", lay.zanc)

    tl.run_step(_meas, measure_slot, slot(9))
    return out
