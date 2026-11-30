"""Flagged variant of the switching round (the first BC7 stabilizer measurement after Steane → BC(ℓ,7)); an
optional route-2 extra, not used by default (the ℓ=5 30-flag variant loses 31% retention).

Background: for route 2 at ℓ=5 with a fully hardened Z-flagged pipe check, only 70 weight-3 malignancies remain in the
whole circuit, all of them switching-round second-CX-layer faults `bc7:cx2[Y:d7,Y:anc]×3`: a hook on the
ancilla after layer 2 (X on an X-check ancilla, Z on a Z-check ancilla) spreads to the data through layers
3..8. Among the 7 same-type checks of one row (check number c = i·7 + j, fixed i), any three whose j lie on a
Fano line {0,1,3}+k (mod 7) each taking this fault assemble "X̄ on one ring + Z̄ on another".

Method: standard flagged fault-tolerant syndrome measurement, added only on the checks that need it.
  * X-check ancilla (|+⟩, control): flag |0⟩, CX(ancilla → flag) twice, measure Z; an X on the ancilla between
    the two couplings flips the flag.
  * Z-check ancilla (|0⟩, target): flag |+⟩, CX(flag → ancilla) twice, measure X; a Z on the ancilla between
    the two couplings flips the flag.
  * Fault-free flag outcomes are deterministic 0 (the ancilla only controls / is only controlled in the data
    CXs, the two couplings cancel); each forms its own detector.
  * The two couplings each take one newly inserted CX layer: after layer a and after layer b (window=(a, b),
    0 ≤ a < b ≤ 8). Every ancilla and every data qubit is busy in each of the 8 CX layers, so there is no free
    slot to reuse — layers must be added; all flags share the same two new layers.
  * The flag reset goes into layer a's step (a = 0: the reset step), the measurement into layer b+1's step
    (b = 8: the measurement step), to minimize idling.
  * One independent flag per check (a single flag watching several ancillas would need more couplings and
    hence more layers).
  * Minimal check set: one Fano line per row and type (a line intersects all 7 lines, and 3 is the minimum of
    a blocking set); ℓ=5 gives 2·ℓ·3 = 30 flags.

Flag qubits are supplied by the caller (route 2 uses the 2·6ℓ BC13 ancillas not yet active in the switching
round, adding no physical qubits, hence at most 6ℓ flags per type). This module does not change
core/rounds.py's default round; the caller (routes/route2.py's bc7_flags) uses it only when explicitly asked.
"""
from __future__ import annotations

from dataclasses import dataclass

from .codes import SCHED_X, SCHED_Z
from .rounds import SyndromeLayout
from .timeline import Timeline

FANO_LINE = (0, 1, 3)          # difference set on Z_7: {0,1,3}+k (mod 7) gives the 7 lines


@dataclass(frozen=True)
class BC7FlagSpec:
    """The checks to flag (check numbers per type) and the coupling window (a, b): the first coupling after
    CX layer a, the second after layer b."""
    x_checks: tuple[int, ...]
    z_checks: tuple[int, ...]
    window: tuple[int, int] = (1, 2)

    def __post_init__(self):
        a, b = self.window
        if not (0 <= a < b <= 8):
            raise ValueError("window must satisfy 0 <= a < b <= 8")
        if len(set(self.x_checks)) != len(self.x_checks) or len(set(self.z_checks)) != len(self.z_checks):
            raise ValueError("duplicate check numbers")

    @property
    def n_flags(self) -> int:
        return len(self.x_checks) + len(self.z_checks)


def fano_line_spec(l: int, m: int = 7, line=FANO_LINE, types: str = "XZ", window=(1, 2)) -> BC7FlagSpec:
    """Take, for each row i (check numbers i·m + j), the checks with j ∈ line; types selects which of X/Z get
    flags."""
    if m != 7:
        raise ValueError("Fano lines are defined only for m = 7")
    cs = tuple(i * m + j for i in range(l) for j in line)
    return BC7FlagSpec(x_checks=cs if "X" in types else (), z_checks=cs if "Z" in types else (), window=tuple(window))


PRESETS = {
    "fano013": lambda l: fano_line_spec(l),                       # default window (1,2): covers layer 2 only
    "fano013_w02": lambda l: fano_line_spec(l, window=(0, 2)),
    "fano013_w18": lambda l: fano_line_spec(l, window=(1, 8)),
    "fano013_X": lambda l: fano_line_spec(l, types="X"),
    "fano013_Z": lambda l: fano_line_spec(l, types="Z"),
}


def resolve_spec(spec, l: int) -> BC7FlagSpec:
    if isinstance(spec, BC7FlagSpec):
        return spec
    if isinstance(spec, str) and spec in PRESETS:
        return PRESETS[spec](l)
    raise ValueError(f"bc7_flags must be a BC7FlagSpec or one of {sorted(PRESETS)}")


def flagged_syndrome_round(tl: Timeline, lay: SyndromeLayout, spec: BC7FlagSpec, flag_qubits: list[int],
                           reset_slot=None, measure_slot=None, prefix: str = "bc7") -> tuple[dict, list[str]]:
    """One flagged syndrome-measurement round (8 + 2 CX layers, 12 steps in total). flag_qubits: the physical
    flag qubits (the first len(x_checks) go to the X checks).

    Returns ({"X": X-check measurement records, "Z": Z-check measurement records, "flags": [(basis,
    measurement record, type, check number)]}, step labels). basis = the flag's measurement basis (an X-check
    flag is measured in Z → "Z"; a Z-check flag in X → "X"), for detector coordinates."""
    terms, nchk = lay.code.terms, lay.code.nchk
    if len(flag_qubits) < spec.n_flags:
        raise ValueError("not enough flag qubits")
    if max(list(spec.x_checks) + list(spec.z_checks) + [-1]) >= nchk:
        raise ValueError("check number out of range")
    fx = list(map(int, flag_qubits[:len(spec.x_checks)]))
    fz = list(map(int, flag_qubits[len(spec.x_checks):spec.n_flags]))
    busy = set(lay.data) | set(lay.xanc) | set(lay.zanc)
    if busy & (set(fx) | set(fz)):
        raise ValueError("flag qubits overlap this round's data / ancillas")
    a, b = spec.window
    couple = ([(lay.xanc[c], f) for c, f in zip(spec.x_checks, fx)]
              + [(f, lay.zanc[c]) for c, f in zip(spec.z_checks, fz)])
    out: dict = {"flags": []}
    labels: list[str] = []

    def reset_flags(s):
        s.reset("Z", fx)
        s.reset("X", fz)

    def measure_flags(s):
        rx = s.measure("Z", fx)
        rz = s.measure("X", fz)
        out["flags"] = ([("Z", r, "X", c) for r, c in zip(rx, spec.x_checks)]
                        + [("X", r, "Z", c) for r, c in zip(rz, spec.z_checks)])

    def _reset(s):
        s.reset("X", lay.xanc)
        s.reset("Z", lay.zanc)

    def _couple(s):
        s.cx(couple)

    tl.run_step(_reset, reset_slot, reset_flags if a == 0 else None)
    labels.append(f"{prefix}:reset")
    if a == 0:
        tl.run_step(_couple)
        labels.append(f"{prefix}:flag1")
    for t in range(8):
        prs = [(lay.xanc[c], lay.data[terms[c][SCHED_X[t]]]) for c in range(nchk)]
        prs += [(lay.data[terms[c][SCHED_Z[t]]], lay.zanc[c]) for c in range(nchk)]
        k = t + 1
        extra = reset_flags if (k == a) else (measure_flags if k == b + 1 else None)
        tl.run_step(lambda s, prs=prs: s.cx(prs), extra)
        labels.append(f"{prefix}:cx{k}")
        if k == a:
            tl.run_step(_couple)
            labels.append(f"{prefix}:flag1")
        elif k == b:
            tl.run_step(_couple)
            labels.append(f"{prefix}:flag2")

    def _meas(s):
        out["X"] = s.measure("X", lay.xanc)
        out["Z"] = s.measure("Z", lay.zanc)

    tl.run_step(_meas, measure_slot, measure_flags if b == 8 else None)
    labels.append(f"{prefix}:meas")
    return out, labels


def emit_flag_detectors(tl: Timeline, out: dict, layer: int, index0: int) -> int:
    """One detector per flag outcome, coordinates (layer, measurement basis, index0 + index within that
    basis). Returns the number of detectors."""
    cnt = {"X": 0, "Z": 0}
    for basis, r, _typ, _c in out["flags"]:
        tl.detector([r], layer, basis, index0 + cnt[basis])
        cnt[basis] += 1
    return len(out["flags"])
