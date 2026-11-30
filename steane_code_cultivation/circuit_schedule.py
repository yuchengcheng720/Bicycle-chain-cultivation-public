# -*- coding: utf-8 -*-
"""Scheduling of the stage-1 circuit and noising of the compact-scheduled circuit.

Two schedules (`injection_circuit.make_cultivation_circuit(schedule=...)`):

- "gen": the vendored gen `LayerCircuit.with_locally_optimized_layers()` output, unchanged. The
  double + gen configuration requires passing schedule="gen" explicitly.
- "compact" (default): a conservative post-processing of the gen-scheduled **noiseless** circuit
  enforcing rule 5 (prepare new qubits as late as possible, measure them as soon as they are used,
  parallelize whenever possible) and rule 3 (measurements and resets never coincide, no MR) of the
  "noise and scheduling conventions" in switching/README.md.

Noise on compact circuits: instead of gen `uniform_depolarizing` (which adds idle DEPOLARIZE1 on
unprepared qubits, adds DEPOLARIZE1 after the measurement on already-measured qubits, and writes
measurements as M(p)), noise is written directly on the same step table following rules 1-6 of
switching/README.md (`_emit(p=...)`, via `CompactCircuit.rule_noisy`;
`injection_circuit.make_noisy_circuit` dispatches automatically for compact circuits). The stim DEMs
of the two writings agree item by item (tests/test_formal_circuit.py). The step-by-step legality
audit is noise_audit.py. Noising of the gen schedule uses gen `uniform_depolarizing`.

Rules of compact (only resets and measurements move; the steps and relative order of CX and
single-qubit gates are never touched):

  (1) a reset (R / RX) moves to the step immediately before that qubit's next operation (ALAP);
  (2) a measurement (M / MX) moves to the step immediately after that qubit's previous operation
      (ASAP); the target steps of (1) and (2) are computed from the pre-move circuit and applied
      one by one;
  (3) empty steps are dropped;
  (4) repeatedly merge until a fixed point: a step containing only resets merges into the previous
      step, a step containing only measurements merges into the next step (measurements placed
      before that step's existing operations), provided the two steps share no qubit; merge one spot
      at a time, rescanning from the beginning.

The head/tail MPP boundary sections (the noiseless MPPs of `add_mpp_boundaries`) are kept as-is,
one TICK after each MPP.

rec remapping invariant: measurement results are accounted for by their **absolute indices in the
original circuit** (0-based, one per MPP group); the output circuit renumbers them in the new
emission order (same-name measurements within a step in ascending original index), and every
DETECTOR / OBSERVABLE_INCLUDE references the same **set of original absolute indices**, only
rewritten as rec[-k] relative to the end of the new circuit. All DETECTOR / OBSERVABLE_INCLUDE are
moved to the end of the circuit (full postselection; order and coordinates unchanged).
Therefore, in the noiseless case every detector's / observable's determinacy matches the original
circuit (verified by tests at p=0), and the stim DEM's detector indices and coordinates are
unchanged.

For the two unitary-style circuits (zflag, double), the noiseless output and the rules-direct noisy
output are pinned byte-for-byte by the sha gates in tests/test_formal_circuit.py. On top, the module
runs output-preserving self-checks: at most one operation per qubit per step, each qubit's operation
order unchanged, measurements and resets never synchronized, and noising recognizes only R/RX/M/MX/CX
and single-qubit unitary gates.
"""
from __future__ import annotations

from collections import defaultdict

import stim

SCHEDULES = ("gen", "compact")
DEFAULT_SCHEDULE = "compact"
LEGACY_SCHEDULE = "gen"          # the double + gen configuration

RESET_GATES = frozenset({"R", "RX"})
MEASURE_GATES = frozenset({"M", "MX"})
_FRAME = frozenset({"TICK", "OBSERVABLE_INCLUDE", "DETECTOR", "MPP", "QUBIT_COORDS", "SHIFT_COORDS"})
_NOISE = frozenset({"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1",
                    "PAULI_CHANNEL_2", "E", "ELSE_CORRELATED_ERROR", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"})


def _split(circuit: stim.Circuit):
    """Noiseless circuit -> (coordinate instructions, head MPPs, body step table, tail MPPs,
    annotations, total measurement count).

    Body = from the first non-framework instruction through the last non-framework instruction, up
    to the first tail MPP; each operation of the body step table is
    (gate name, qubit tuple, original absolute measurement id or None). Annotations =
    (name, args, list of original absolute measurement ids)."""
    flat = list(circuit.flattened())            # flattened folds SHIFT_COORDS into the coordinates
    s = 0
    while s < len(flat) and flat[s].name in _FRAME:
        s += 1
    e = len(flat)
    while e > 0 and flat[e - 1].name in _FRAME:
        e -= 1
    while e < len(flat) and flat[e].name != "MPP":
        e += 1
    while e > 0 and flat[e - 1].name == "TICK":
        e -= 1
    nmeas = 0
    coords, head, tail, anns, ticks = [], [], [], [], [[]]
    for i, ins in enumerate(flat):
        n = ins.name
        if n == "QUBIT_COORDS":
            coords.append(ins)
            continue
        if n == "SHIFT_COORDS":
            continue
        if n in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            anns.append((n, ins.gate_args_copy(), [nmeas + t.value for t in ins.targets_copy()]))
            continue
        region = "head" if i < s else ("tail" if i >= e else "body")
        if n == "TICK":
            if region == "body" and ticks[-1]:
                ticks.append([])
            continue
        if n == "MPP":
            if region == "body":
                raise ValueError("compact scheduling does not support MPP inside the body section")
            k = len(ins.target_groups())
            (head if region == "head" else tail).append((ins, list(range(nmeas, nmeas + k))))
            nmeas += k
            continue
        if region != "body":
            raise ValueError(f"boundary section contains a non-MPP instruction {n}")
        if n in _NOISE or ins.gate_args_copy():
            raise ValueError(f"compact scheduling only accepts noiseless circuits, encountered {ins}")
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in ins.targets_copy()):
            raise ValueError(f"compact scheduling does not support classically controlled gates: {ins}")
        for g in ins.target_groups():
            mid = None
            if n in MEASURE_GATES:
                mid = nmeas
                nmeas += 1
            elif n.startswith("M"):
                raise ValueError(f"compact scheduling does not support measurement gate {n} (only M / MX)")
            ticks[-1].append((n, tuple(t.value for t in g), mid))
    if not ticks[-1]:
        ticks.pop()
    return coords, head, ticks, tail, anns, nmeas


def _compact_ticks(ticks: list) -> list:
    """Rules (1)-(4) (see the module docstring). Input and output are both step tables
    (list[list[op]])."""
    T = [list(t) for t in ticks]
    seq = defaultdict(list)                     # qubit -> [(step, op)], per the pre-move circuit
    for ti, ops in enumerate(T):
        for op in ops:
            for q in op[1]:
                seq[q].append((ti, op))
    moves = []
    for q, ops in seq.items():
        for i, (ti, op) in enumerate(ops):
            if op[0] in RESET_GATES and i + 1 < len(ops):
                nt = ops[i + 1][0] - 1
                if nt > ti:
                    moves.append((ti, op, nt))
            if op[0] in MEASURE_GATES and i > 0:
                nt = ops[i - 1][0] + 1
                if nt < ti:
                    moves.append((ti, op, nt))
    for ti, op, nt in moves:
        T[ti].remove(op)
        T[nt].append(op)
    T = [t for t in T if t]
    changed = True
    while changed:
        changed = False
        for i in range(len(T)):
            kinds = {op[0] for op in T[i]}
            if kinds <= RESET_GATES and i > 0:
                prevq = {q for op in T[i - 1] for q in op[1]}
                if not any(q in prevq for op in T[i] for q in op[1]):
                    T[i - 1].extend(T[i])
                    T[i] = []
                    changed = True
            elif kinds <= MEASURE_GATES and i + 1 < len(T):
                nextq = {q for op in T[i + 1] for q in op[1]}
                if not any(q in nextq for op in T[i] for q in op[1]):
                    T[i + 1] = T[i] + T[i + 1]
                    T[i] = []
                    changed = True
            if changed:
                break
        T = [t for t in T if t]
    return T


def _qubit_order(ticks: list) -> dict:
    d = defaultdict(list)
    for ops in ticks:
        for op in ops:
            for q in op[1]:
                d[q].append(op)
    return d


def _self_check(before: list, after: list) -> None:
    """Output-preserving self-checks: at most one operation per qubit per step; each qubit's
    operation sequence unchanged; measurements and resets never synchronized."""
    for ti, ops in enumerate(after):
        qs = [q for op in ops for q in op[1]]
        if len(qs) != len(set(qs)):
            raise AssertionError(f"compact step {ti} has two operations on the same qubit: {ops}")
        kinds = {op[0] for op in ops}
        if kinds & RESET_GATES and kinds & MEASURE_GATES:
            raise AssertionError(f"compact step {ti} synchronizes measurement and reset: {ops}")
    if _qubit_order(before) != _qubit_order(after):
        raise AssertionError("compact changed the operation order on some qubit")


#: Gate noise of rules 1-6 (switching/README.md, "noise and scheduling conventions"): flips
#: after resets and before measurements
RESET_FLIP = {"R": "X_ERROR", "RX": "Z_ERROR"}
MEASURE_FLIP = {"M": "X_ERROR", "MX": "Z_ERROR"}
#: Noise models supported for compact circuits (the main-text uniform model)
NOISE_MODELS = ("uniform",)


def _emit(coords, head, ticks, tail, anns, nmeas_total, p=None, noise="uniform") -> stim.Circuit:
    """Step table -> stim circuit; measurements renumbered in the new emission order, annotations'
    recs rewritten from the original absolute ids and moved to the end.

      p=None: the noiseless circuit. p a number: noise written directly on the same step table per
      rules 1-6 (compact only) —
      X_ERROR(p) / Z_ERROR(p) before M / MX (measurements carry no argument); X_ERROR(p) / Z_ERROR(p)
      after R / RX; DEPOLARIZE2(p) after CX; DEPOLARIZE1(p) after single-qubit gates;
      DEPOLARIZE1(p) on qubits that are prepared (after R / RX) and not yet measured (before M / MX)
      and untouched this step; no noise at all on unprepared or already-measured qubits; the head/tail
      MPP boundary sections are noiseless.
    Noise targets are written in a fixed order (e.g. pre-measurement flips in step-table order, the
    measurements themselves in ascending original id); the full emitted text is pinned byte-for-byte
    by tests/test_formal_circuit.py."""
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")
    noising = p is not None
    p1 = p if noising else None                          # DEPOLARIZE1 argument after single-qubit gates
    c = stim.Circuit()
    for ins in coords:
        c.append(ins)
    newid, cnt = {}, 0
    for ins, ids in head:
        c.append(ins)
        c.append("TICK")
        for i in ids:
            newid[i] = cnt
            cnt += 1
    live = set()                                # prepared-and-unmeasured qubits (used only when noising)
    for ops in ticks:
        groups, order, touched = defaultdict(list), [], set()
        for n, qs, mid in ops:                  # same-name gates merge into one instruction, emitted in first-appearance order
            if n not in groups:
                order.append(n)
            groups[n].append((qs, mid))
            touched.update(qs)
        if noising:                             # pre-measurement flips (targets in step-table order)
            for n in order:
                if n in MEASURE_FLIP:
                    c.append(MEASURE_FLIP[n], [q for qs, _ in groups[n] for q in qs], p)
        for n in order:
            items = groups[n]
            if n in MEASURE_GATES:
                items = sorted(items, key=lambda x: x[1])
            c.append(n, [q for qs, _ in items for q in qs])
            for _, mid in items:
                if mid is not None:
                    newid[mid] = cnt
                    cnt += 1
        if noising:
            for n in order:
                qs = [q for qq, _ in groups[n] for q in qq]
                if n in RESET_FLIP:
                    c.append(RESET_FLIP[n], qs, p)
                elif n == "CX":
                    c.append("DEPOLARIZE2", qs, p)
                elif n not in MEASURE_GATES:
                    if not stim.gate_data(n).is_single_qubit_gate or not stim.gate_data(n).is_unitary:
                        raise ValueError(f"rules-direct noising does not recognize gate {n} (only R/RX/M/MX/CX and single-qubit unitary gates)")
                    c.append("DEPOLARIZE1", qs, p1)         # after single-qubit gates
            idle = sorted(live - touched)
            if idle:
                c.append("DEPOLARIZE1", idle, p)            # prepared, unmeasured, no operation this step
            for n, qs, _ in ops:
                if n in RESET_GATES:
                    live.update(qs)
                if n in MEASURE_GATES:
                    live.difference_update(qs)
        c.append("TICK")
    for ins, ids in tail:
        c.append(ins)
        for i in ids:
            newid[i] = cnt
            cnt += 1
        c.append("TICK")
    if cnt != nmeas_total:
        raise AssertionError(f"measurement count {cnt} != original circuit {nmeas_total}")
    for n, args, recs in anns:
        c.append(n, [stim.target_rec(newid[r] - cnt) for r in recs], args)
    return c


class CompactCircuit(stim.Circuit):
    """The noiseless compact-scheduled circuit (a stim.Circuit subclass; its text is exactly that of
    a plain stim.Circuit).

    It additionally carries the scheduling step table so that `rule_noisy(p)` can write rules-1-6
    noise directly on the same step table; the writing order of noise targets depends on the
    original order inside the step table and cannot be recovered from the noiseless text, so compact
    circuits can only be noised through this object (`injection_circuit.make_noisy_circuit`
    dispatches automatically). Note that `.copy()`, `stim.Circuit(str(...))`, and the like fall back
    to a plain stim.Circuit and drop the step table."""

    _parts: tuple

    def rule_noisy(self, p: float, noise: str = "uniform") -> stim.Circuit:
        """The noised circuit with rules-1-6 direct noise writing (a plain stim.Circuit)."""
        return _emit(*self._parts, p=float(p), noise=noise)


def compact_schedule(circuit: stim.Circuit) -> CompactCircuit:
    """gen-scheduled noiseless circuit -> compact-scheduled noiseless circuit (rules and invariants
    in the module docstring)."""
    coords, head, ticks, tail, anns, nmeas = _split(circuit)
    new = _compact_ticks(ticks)
    _self_check(ticks, new)
    parts = (coords, head, new, tail, anns, nmeas)
    out = CompactCircuit()
    out += _emit(*parts)
    out._parts = parts
    return out


def is_compact_form(circuit: stim.Circuit) -> bool:
    """Whether a plain stim.Circuit is already in compact-scheduled form (a fixed point of compact).
    Used to intercept compact circuits that lost their step table."""
    try:
        return str(compact_schedule(circuit)) == str(circuit)
    except (ValueError, AssertionError):
        return False


#: compact is defined and verified only for these (inject style, check) pairs. On the other
#: combinations the rules would violate rule 3 (degenerate: resets merged into measurement steps;
#: single2: cat resets merged into measurement steps) or hit unsupported classically controlled gates
#: (bell's feed-forward CX rec[-k]); those are rejected outright rather than silently changing the rules.
COMPACT_SUPPORTED = (("unitary", "double"), ("unitary", "zflag"))


def apply_schedule(circuit: stim.Circuit, schedule: str) -> stim.Circuit:
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    return circuit if schedule == "gen" else compact_schedule(circuit)


def body_steps(circuit: stim.Circuit) -> int:
    """Number of body steps (head/tail MPP boundary sections not counted)."""
    return len(_split(circuit)[2])


def rule5_census(circuit: stim.Circuit) -> dict:
    """Rule 3 / 5 census (noiseless circuit, body section).

    - mr_same_qubit_steps: count of measure-then-reset on the same qubit within one step (MR merges);
    - reset_measure_same_step: number of steps containing both resets and measurements;
    - wait_after_reset: total idle steps between a reset and that qubit's first use (rule 5 "ready
      one step before first use" -> should be 0);
    - wait_before_measure: total idle steps between a qubit's last use and its measurement ("measure
      as soon as used" -> should be 0);
    - reset_only_mergeable / measure_only_mergeable: steps containing only resets (measurements) that
      could merge into the previous (next) step but did not ("parallelize whenever possible" -> 0);
    - max_ops_per_qubit_per_step: cap on operations per qubit per step (should be 1)."""
    ticks = _split(circuit)[2]
    seq = defaultdict(list)
    for ti, ops in enumerate(ticks):
        for op in ops:
            for q in op[1]:
                seq[q].append((ti, op[0]))
    wr = wm = 0
    for ops in seq.values():
        for i, (ti, n) in enumerate(ops):
            if n in RESET_GATES and i + 1 < len(ops):
                wr += ops[i + 1][0] - ti - 1
            if n in MEASURE_GATES and i > 0:
                wm += ti - ops[i - 1][0] - 1
    mr = rm = r_merge = m_merge = 0
    maxops = 0
    for ti, ops in enumerate(ticks):
        kinds = {op[0] for op in ops}
        qs = [q for op in ops for q in op[1]]
        maxops = max(maxops, max((qs.count(q) for q in set(qs)), default=0))
        if kinds & RESET_GATES and kinds & MEASURE_GATES:
            rm += 1
            meas_q = {q for op in ops if op[0] in MEASURE_GATES for q in op[1]}
            mr += sum(1 for op in ops if op[0] in RESET_GATES for q in op[1] if q in meas_q)
        here = set(qs)
        if kinds <= RESET_GATES and ti > 0 and not here & {q for op in ticks[ti - 1] for q in op[1]}:
            r_merge += 1
        if kinds <= MEASURE_GATES and ti + 1 < len(ticks) and not here & {q for op in ticks[ti + 1] for q in op[1]}:
            m_merge += 1
    return {"body_steps": len(ticks), "mr_same_qubit_steps": mr, "reset_measure_same_step": rm,
            "wait_after_reset": wr, "wait_before_measure": wm, "reset_only_mergeable": r_merge,
            "measure_only_mergeable": m_merge, "max_ops_per_qubit_per_step": maxops}


#: Swap table for the Y variant: S <-> S_DAG
_Y_SWAP = {"S": "S_DAG", "S_DAG": "S"}


def y_target_compact(circuit: "CompactCircuit") -> "CompactCircuit":
    """Compact noiseless circuit (S-version text: injects S_DAG, check sandwich S_DAG…S) -> the
    stage-1 |Y⟩ variant (used by run_formal --mode Y).

    Two changes; the noise placement never moves (the step table's steps, qubits, and measurement ids
    are unchanged, rule_noisy writes the same noise — S and S_DAG are both
    single-qubit gates; the DEM equals the original circuit item by item,
    verified in tests/test_y_mode.py):
      1. S <-> S_DAG swapped in the body step table:
         inject S|+⟩ instead of S†|+⟩, the check block's sandwich becomes S…S_DAG, and the measured
         operator = the product of S†XS = (−Y)^⊗7 = −Y^⊗7 = Ȳ (Ȳ := iX̄Z̄ = −Y^⊗7).
         The noiseless output is Y^⊗7 = −1, i.e. Ȳ = +1 (the original S version outputs Y^⊗7 = +1,
         i.e. Ȳ = −1), matching the Ȳ = +1 input convention of switching/routes/route2_y.py.
      2. The Y^⊗7 group of the noiseless tail MPP boundary becomes −Y^⊗7 (first target inverted,
         `MPP !Y…`), i.e. it reads Ȳ directly.
         This change is mandatory: stim's detectors/obs are taken relative to the noiseless
         reference and would be fine unchanged; but clifft sample_survivors judges obs by the
         **absolute parity** of the measurement results (observed: swapping only, without the
         boundary change, gives clifft noiseless logical_errors = shots while stim gives 0). After
         the change obs = Ȳ readout ⊕ final check, the noiseless absolute parity is 0, and the two
         simulators agree. The tail boundary section is noiseless, so changing it does not touch any
         noise.
    """
    if not isinstance(circuit, CompactCircuit):
        raise TypeError("y_target_compact only accepts a compact-scheduled CompactCircuit (the step table carries the noise placement)")
    coords, head, ticks, tail, anns, nmeas = circuit._parts
    ticks2 = [[(_Y_SWAP.get(n, n), qs, mid) for n, qs, mid in ops] for ops in ticks]
    tail2, n_y = [], 0
    for ins, ids in tail:
        if ins.name == "MPP":
            tg = ins.targets_copy()
            for k, t in enumerate(tg):
                if t.is_y_target and (k == 0 or not tg[k - 1].is_combiner):
                    if t.is_inverted_result_target:
                        raise ValueError("tail Y group already inverted; should not be swapped again")
                    tg[k] = stim.target_y(t.value, invert=True)
                    n_y += 1
            ins = stim.CircuitInstruction("MPP", tg, ins.gate_args_copy())
        tail2.append((ins, ids))
    if n_y != 1:
        raise AssertionError(f"tail boundary must contain exactly 1 Y group (Y^⊗7 readout), got {n_y}")
    parts = (coords, head, ticks2, tail2, anns, nmeas)
    out = CompactCircuit()
    out += _emit(*parts)
    out._parts = parts
    return out
