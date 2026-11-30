# -*- coding: utf-8 -*-
"""Step-by-step noise audit of noised circuits.

`audit_noise_steps(noisy, p)` walks a noised S-version stim circuit (before the T-mode rewrite) TICK
by TICK and checks every qubit of every step against rules 1-6 of the "noise and scheduling
conventions" in switching/README.md:

Qubit states: unprepared (never R/RX) -> live (after R/RX) -> measured (after M/MX; a further R/RX
returns the qubit to live). A step containing an MPP is a boundary (head preparation / tail readout
sandwich); noise is neither required nor allowed there; qubits touched by an MPP count as prepared
(a projective measurement does not destroy the qubit).

Legal noise (every noise-target qubit must fall under one of these):
  - qubits with no operation this step that were live before the step: DEPOLARIZE1(p);
  - qubits reset (R / RX) this step: X_ERROR(p) / Z_ERROR(p) after that instruction;
  - qubits measured (M / MX) this step: X_ERROR(p) / Z_ERROR(p) before that instruction, and live
    before the step;
  - the qubit pair of a CX this step: DEPOLARIZE2(p) after that CX, targeting the same pair;
  - qubits with a single-qubit unitary gate this step: DEPOLARIZE1(p) after that gate.

Violation categories (counting unit: one "step × qubit", or one target of an argument-carrying
measurement):
  noise_on_unprepared      noise on an unprepared qubit (including noise before a reset)
  noise_on_measured        noise on an already-measured qubit (including noise after a measurement)
  noise_misplaced          the qubit is live, but the noise kind, position, or pairing does not match
                           this step's operations
  idle_missing_dep1        a live qubit with no operation this step lacks DEPOLARIZE1(p)
  stacked_noise            two or more noise channels on the same qubit in the same step
  parametrized_measurement measurements carrying arguments (M(p), MX(p), MPP(p), etc.; counted per
                           target)
  gate_noise_missing       R/RX/M/MX/CX/single-qubit gate missing its one rule-required noise
  noise_in_boundary        noise on an MPP boundary step
  wrong_probability        the noise argument is not [p]
  multi_op                 two or more non-MPP operations on the same qubit in the same step (a
                           scheduling problem; reported in passing)

Returns {"ok": bool, "steps": step count, "counts": {category: count}, "examples": {category: [first
5 examples]}}.
"""
from __future__ import annotations

from collections import defaultdict

import stim

CATEGORIES = ("noise_on_unprepared", "noise_on_measured", "noise_misplaced", "idle_missing_dep1", "stacked_noise",
              "parametrized_measurement", "gate_noise_missing", "noise_in_boundary", "wrong_probability", "multi_op")
RESET_FLIP = {"R": "X_ERROR", "RX": "Z_ERROR"}
MEASURE_FLIP = {"M": "X_ERROR", "MX": "Z_ERROR"}
NOISE_MODELS = ("uniform",)
_ANNOT = frozenset({"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"})


def _is_noise(name: str) -> bool:
    g = stim.gate_data(name)
    return g.is_noisy_gate and not g.produces_measurements and not g.is_reset


def _steps(circuit: stim.Circuit) -> list:
    """flattened circuit -> step table; each step is [(index, instruction)], TICK-separated,
    annotations skipped."""
    steps, cur = [], []
    for ins in circuit.flattened():
        if ins.name == "TICK":
            steps.append(cur)
            cur = []
        elif ins.name not in _ANNOT:
            cur.append((len(cur), ins))
    if cur:
        steps.append(cur)
    return [s for s in steps if s]


def audit_noise_steps(circuit: stim.Circuit, p: float, noise: str = "uniform") -> dict:
    """Step-by-step noise audit (rules and categories in the module docstring). circuit is the noised
    S-version stim circuit."""
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")
    counts = {c: 0 for c in CATEGORIES}
    examples = defaultdict(list)

    def bad(cat, step, q, detail):
        counts[cat] += 1
        if len(examples[cat]) < 5:
            examples[cat].append({"step": step, "qubit": q, "detail": detail})

    state: dict = {}                                    # qubit -> "live" / "measured"; default unprepared
    steps = _steps(circuit)
    for si, step in enumerate(steps):
        boundary = any(ins.name == "MPP" for _, ins in step)
        ops = defaultdict(list)                         # qubit -> [(index, gate name, partner qubit or None)]
        noises = defaultdict(list)                      # qubit -> [(index, noise name, partner qubit or None, args)]
        for k, ins in step:
            n, args = ins.name, ins.gate_args_copy()
            if _is_noise(n):
                for grp in ins.target_groups():
                    qs = [t.value for t in grp]
                    for q in qs:
                        partner = next((x for x in qs if x != q), None) if len(qs) == 2 else None
                        noises[q].append((k, n, partner, args))
                continue
            g = stim.gate_data(n)
            if g.produces_measurements and args:
                for grp in ins.target_groups():
                    bad("parametrized_measurement", si, [t.value for t in grp if t.is_qubit_target], ins.name)
            for grp in ins.target_groups():
                qs = [t.value for t in grp if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target]
                for q in qs:
                    partner = next((x for x in qs if x != q), None) if (len(qs) == 2 and n != "MPP") else None
                    ops[q].append((k, n, partner))
        for q in sorted(set(ops) | set(noises) | {q for q, s in state.items() if s == "live"}):
            s0 = state.get(q, "unprepared")
            qops, qn = ops.get(q, []), noises.get(q, [])
            if len([o for o in qops if o[1] != "MPP"]) > 1:     # multiple MPP groups sharing a qubit in a boundary step is a normal readout
                bad("multi_op", si, q, [o[1] for o in qops])
            if len(qn) > 1:
                bad("stacked_noise", si, q, [x[1] for x in qn])
            op = qops[0] if qops else None
            legal = 0
            for k, nname, npart, args in qn:
                want = p
                if list(args) != [want]:
                    bad("wrong_probability", si, q, f"{nname}{args}")
                if boundary:
                    bad("noise_in_boundary", si, q, nname)
                    continue
                if op is None:
                    if s0 == "live" and nname == "DEPOLARIZE1":
                        legal += 1
                    else:
                        bad({"unprepared": "noise_on_unprepared", "measured": "noise_on_measured"}.get(
                            s0, "noise_misplaced"), si, q, f"idle {nname}")
                    continue
                ok_, oname, opart = op
                after = k > ok_
                if oname in RESET_FLIP:
                    if after and nname == RESET_FLIP[oname]:
                        legal += 1
                    elif not after and s0 in ("unprepared", "measured"):
                        bad("noise_on_unprepared" if s0 == "unprepared" else "noise_on_measured", si, q,
                            f"{nname} before {oname}")
                    else:
                        bad("noise_misplaced", si, q, f"{nname} vs {oname}")
                elif oname in MEASURE_FLIP:
                    if after:
                        bad("noise_on_measured", si, q, f"{nname} after {oname}")
                    elif s0 != "live":
                        bad("noise_on_unprepared" if s0 == "unprepared" else "noise_on_measured", si, q,
                            f"{nname} before {oname} but the qubit is not live")
                    elif nname == MEASURE_FLIP[oname]:
                        legal += 1
                    else:
                        bad("noise_misplaced", si, q, f"{nname} vs {oname}")
                elif oname == "CX":
                    if after and nname == "DEPOLARIZE2" and npart == opart:
                        legal += 1
                    else:
                        bad("noise_misplaced", si, q, f"{nname}(partner {npart}) vs CX(partner {opart})")
                else:
                    g = stim.gate_data(oname)
                    if g.is_single_qubit_gate and g.is_unitary and after and nname == "DEPOLARIZE1":
                        legal += 1
                    else:
                        bad("noise_misplaced", si, q, f"{nname} vs {oname}")
            if not boundary:
                if op is None and s0 == "live" and legal == 0:
                    bad("idle_missing_dep1", si, q, "")
                elif op is not None and legal == 0:
                    oname = op[1]
                    g = stim.gate_data(oname)
                    needs = oname in RESET_FLIP or oname in MEASURE_FLIP or oname == "CX" or \
                        (g.is_single_qubit_gate and g.is_unitary)
                    if needs:
                        bad("gate_noise_missing", si, q, oname)
            for _, oname, _ in qops:                    # post-step state
                if oname in RESET_FLIP or oname == "MPP":
                    state[q] = "live"
                elif oname in MEASURE_FLIP or stim.gate_data(oname).produces_measurements:
                    state[q] = "measured"
    return {"ok": not any(counts.values()), "steps": len(steps), "counts": counts, "examples": dict(examples)}
