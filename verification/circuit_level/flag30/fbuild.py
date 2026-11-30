"""F30: the route-2 CATM3_Z check circuit with the fano013 flags on the switching round (the first
BC7 stabilizer round after Steane -> BC(5,7)).

Everything is built from the shipped switching module: the CATM3_Z context (codes, layouts, gauge
fix, cat schedule plan) is routes.route2.catm3z_context — the very machinery behind
routes.route2._build_catm3z — and the flagged round below is core.flag_rounds.flagged_syndrome_round
(the shipped bc7_flags implementation) extended with the per-step parallel cat slot, exactly as
core.rounds.syndrome_round's step_slot: the CATM3_Z cat preparation keeps running inside the BC7 CX
layers 4-8 while the two flag-coupling layers are inserted after CX layers 1 and 2; the inserted
coupling layers get no slot (the cat schedule stays aligned with the data CX layers). Flag qubits =
the BC13 X/Z ancillas not yet active in the switching round (xanc[k7:] + zanc[k7:], the first
n_flags of them), one detector per flag outcome in layer 1 (hard postselection), as in
routes.route2's bc7_flags path. Roles mark them "bc7flag".

build() also returns a schedule check (sched): the flag qubits must not intersect the cat qubits,
must be outside the live set when the switching round starts and after it ends, must not be touched
by the check body / BC13 round-1 reset, and every switching step's own operations, flag operations
and cat slot must touch pairwise disjoint qubit sets (the Timeline's synchronous conflict check
backs this up). sched["ok"] is False if any of these fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                   # repository root
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.boundaries import final_mpp, input_blocks_route2, readout_route2, ref_coupler  # noqa: E402
from core.codes import SCHED_X, SCHED_Z  # noqa: E402
from core.detectors import emit_anchor, emit_diff, junction_anchor  # noqa: E402
from core.double_check import cat_ref_coupling, emit_cat_detectors, emit_feedforward  # noqa: E402
from core.flag_rounds import emit_flag_detectors, resolve_spec  # noqa: E402
from core.rounds import _guarded, syndrome_round  # noqa: E402  (_guarded: the same guard
# syndrome_round puts around step_slot)
from core.timeline import SwitchCircuit, Timeline  # noqa: E402
from routes.route2 import GATES, POSTSELECT_LAYERS, catm3z_context, catm3z_roles, noise_model  # noqa: E402


def _ops_qubits(o: dict) -> set:
    """The qubits touched by one cat-schedule cell {kind: items} (CatPlan.ops values)."""
    qs = set()
    for kind, items in o.items():
        for x in items:
            qs |= set(x) if kind == "CX" else {x[1]} if kind in ("MX", "MZ") else {x}
    return qs


def flagged_syndrome_round_slots(tl: Timeline, lay, spec, flag_qubits, step_slot=None, slot_qubits=None,
                                 measure_slot=None, prefix: str = "bc7"):
    """core.flag_rounds.flagged_syndrome_round (line-for-line) with one addition: the per-step
    parallel slot step_slot(i) (i = 0 reset, 1..8 CX, 9 measurement), guarded against slot_qubits as
    in core.rounds.syndrome_round, registered after the round's own operations and the flag
    reset/measurement extras; measure_slot takes the parallel slot of the measurement step (the
    CATM3_Z head). The two inserted coupling layers get no slot. Returns (records, labels, steps_q,
    flag_qubits_used) with steps_q = [(label, qubits touched by the round + flags, step index)]."""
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
    allowed = None if slot_qubits is None else frozenset(int(q) for q in slot_qubits)

    def slot(i):
        return None if step_slot is None else _guarded(step_slot(i), allowed)

    a, b = spec.window
    couple = ([(lay.xanc[c], f) for c, f in zip(spec.x_checks, fx)]
              + [(f, lay.zanc[c]) for c, f in zip(spec.z_checks, fz)])
    out: dict = {"flags": []}
    labels: list[str] = []
    steps_q: list[tuple[str, set, set]] = []          # (label, round + flag qubits, step index for the cat slot)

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

    tl.run_step(_reset, slot(0), reset_flags if a == 0 else None)
    labels.append(f"{prefix}:reset")
    steps_q.append((labels[-1], set(lay.xanc) | set(lay.zanc) | (set(fx + fz) if a == 0 else set()), 0))
    if a == 0:
        tl.run_step(_couple)
        labels.append(f"{prefix}:flag1")
        steps_q.append((labels[-1], {q for pr in couple for q in pr}, None))
    for t in range(8):
        prs = [(lay.xanc[c], lay.data[terms[c][SCHED_X[t]]]) for c in range(nchk)]
        prs += [(lay.data[terms[c][SCHED_Z[t]]], lay.zanc[c]) for c in range(nchk)]
        k = t + 1
        extra = reset_flags if (k == a) else (measure_flags if k == b + 1 else None)
        tl.run_step(lambda s, prs=prs: s.cx(prs), extra, slot(k))
        labels.append(f"{prefix}:cx{k}")
        steps_q.append((labels[-1], {q for pr in prs for q in pr} | (set(fx + fz) if extra else set()), k))
        if k == a:
            tl.run_step(_couple)
            labels.append(f"{prefix}:flag1")
            steps_q.append((labels[-1], {q for pr in couple for q in pr}, None))
        elif k == b:
            tl.run_step(_couple)
            labels.append(f"{prefix}:flag2")
            steps_q.append((labels[-1], {q for pr in couple for q in pr}, None))

    def _meas(s):
        out["X"] = s.measure("X", lay.xanc)
        out["Z"] = s.measure("Z", lay.zanc)

    tl.run_step(_meas, measure_slot, measure_flags if b == 8 else None)
    labels.append(f"{prefix}:meas")
    steps_q.append((labels[-1], set(lay.xanc) | set(lay.zanc) | (set(fx + fz) if b == 8 else set()), 9))
    return out, labels, steps_q, fx + fz


def build(p: float = 1e-3, p_init: float = 3.356e-7, l: int = 5, rounds13: int = 7, version: str = "clifft",
          coords: bool = False, flags: str = "fano013", noise: str = "uniform") -> tuple:
    """The F30 circuit: routes.route2._build_catm3z (line-for-line, from the shipped module) with the
    BC7 round replaced by the flagged round above (flags = a core.flag_rounds preset name). Returns
    (SwitchCircuit, roles, sched)."""
    if l != 5 or rounds13 < 1:
        raise ValueError("F30 supports only l=5 and rounds13 >= 1")
    ctx = catm3z_context(l)
    c7, c13, bell, lay7, lay13, pbase, D1, gf, plan = (ctx[k] for k in ("c7", "c13", "bell", "lay7", "lay13",
                                                                        "pbase", "D1", "gf", "plan"))
    k7, k13 = c7.nchk, c13.nchk
    n_cat = len(plan.cat)
    nref = 2 * l if version == "stim_ref" else 0
    refs = [pbase + n_cat + k for k in range(nref)]
    nq = pbase + n_cat + nref
    gates = GATES[version]
    cat = set(plan.cat)
    tl = Timeline(p, quiet=refs, coords=coords, noise=noise)
    labels: list[str] = []
    out: dict = {}

    m0 = input_blocks_route2(tl, lay7, version, refs, p_init, "abs")
    # stim_ref absolute frame: at step t_c (all three merge roots already in their cats), after that
    # step's other operations, a noiseless CX(three merge roots -> all reference qubits)
    t_c, c_roots = cat_ref_coupling(plan)
    cpl = ref_coupler(refs)(c_roots) if version == "stim_ref" else None

    def cslot(t):
        base = plan.slot(t, gates, out)
        if cpl is None or t != t_c:
            return base
        return lambda s: (base(s) if base is not None else None, cpl(s))

    # ---- one flagged BC7 round (8 + 2 CX layers, 12 steps): the cat preparation keeps its parallel
    # slots in the reset step and CX layers 1-8 (t = i - 9), the head slot of the measurement step is
    # the measure_slot; first-layer anchor + one detector per flag outcome ----
    fspec = resolve_spec(flags, l)
    fq_all = list(map(int, lay13.xanc[k7:])) + list(map(int, lay13.zanc[k7:]))
    live0 = set(tl.live)
    r7, lab7, steps_q, fq = flagged_syndrome_round_slots(
        tl, lay7, fspec, fq_all,
        step_slot=lambda i: cslot(i - 9) if i <= 8 else None, slot_qubits=cat,
        measure_slot=cslot(0))
    labels += lab7
    # ---- schedule check ----
    cat_roles = {int(q) for q, r in plan.roles.items() if str(r).startswith("acc")}
    fqs = set(fq)
    rows, conflicts = [], []
    for lab, own, k in steps_q:
        cat_q = _ops_qubits(plan.ops.get(k - 9, {})) if k is not None else set()
        if k == 9:
            cat_q = _ops_qubits(plan.ops.get(0, {}))
        ov = sorted(own & cat_q)
        if ov:
            conflicts.append((lab, ov))
        rows.append(dict(step=lab, n_round_ops=len(own), n_cat_ops=len(cat_q), cat_x_flag=sorted(cat_q & fqs),
                         overlap=ov))
    body_touch = set().union(set(), *[_ops_qubits(plan.ops.get(t, {})) for t in range(1, plan.B + 2)])
    sched = dict(flags=flags, window=list(fspec.window), n_flags=fspec.n_flags, x_checks=list(fspec.x_checks),
                 z_checks=list(fspec.z_checks), flag_qubits=fq, flag_qubit_range=[min(fq), max(fq)],
                 n_cat=len(cat_roles), cat_range=[min(cat_roles), max(cat_roles)], flag_x_cat=sorted(fqs & cat_roles),
                 flag_live_at_bc7_start=sorted(fqs & live0), flag_live_after_bc7=sorted(fqs & set(tl.live)),
                 flag_x_check_body_and_tail=sorted(fqs & body_touch),
                 cat_ops_t=sorted(t for t in plan.ops if t <= 0), steps=rows, conflicts=conflicts,
                 ok=not conflicts and not (fqs & cat_roles) and not (fqs & live0) and not (fqs & set(tl.live))
                 and not (fqs & body_touch))
    for typ in ("X", "Z"):
        emit_anchor(tl, D1, r7[typ], 1, typ)
    n_flag_det = emit_flag_detectors(tl, r7, 1, len(D1))
    n_ff = emit_feedforward(tl, lay7, gf, r7)

    # ---- the check body's B steps (last step in parallel: Bell a-bit RX, b-bit R) ----
    a_ids, b_ids = [a for a, _ in bell], [b for _, b in bell]

    def bell_prep(s):
        s.reset("X", a_ids)
        s.reset("Z", b_ids)

    for k in range(1, plan.B + 1):
        tl.run_step(cslot(k), bell_prep if k == plan.B else None)
        labels.append(f"check:cat{k}")

    # ---- BC13: the round-1 reset step = the tail slot (Bell CX(a->b), the data T†, the merge); the
    # round-1 CX/measurement steps take the merge in parallel; junction anchor I₂ ----
    tail = cslot(plan.B + 1)
    J = junction_anchor(l)
    prev = None
    for r in range(1, rounds13 + 1):
        if r == 1:
            def slot(s):
                s.cx(bell)
                if tail is not None:
                    tail(s)
            rec = syndrome_round(tl, lay13, reset_slot=slot,
                                 step_slot=lambda i: cslot(plan.B + 1 + i) if i >= 1 else None,
                                 slot_qubits=cat)
        else:
            rec = syndrome_round(tl, lay13)
        labels += [f"bc13r{r}:reset"] + [f"bc13r{r}:cx{t + 1}" for t in range(8)] + [f"bc13r{r}:meas"]
        if r == 1:
            emit_cat_detectors(tl, plan, out, 2, m0)
        for typ in ("X", "Z"):
            if r == 1:
                for i, row in enumerate(J):
                    tl.detector([rec[typ][c] for c in np.nonzero(row[:k13])[0]], 3, typ, i)
            else:
                emit_diff(tl, rec[typ], prev[typ], r + 2, typ)
        prev = rec
    for typ in ("X", "Z"):
        emit_diff(tl, final_mpp(tl, lay13, typ), prev[typ], rounds13 + 3, typ)
    readout_route2(tl, lay13, version, refs, "abs")

    text = tl.text()
    layer, basis = tl.detector_layer, tl.detector_basis
    if version == "clifft":
        circ = text
    else:
        import stim
        circ = stim.Circuit(text)
        assert circ.num_detectors == len(layer) and circ.num_observables == len(tl.obs_desc)
    assert len(labels) == tl.num_steps
    roles = catm3z_roles(ctx)
    for q in fq:
        roles[int(q)] = "bc7flag"
    ref_coupling = None if cpl is None else dict(step_label=labels[t_c + 9], t=t_c, qubits=list(c_roots),
                                                 refs=list(refs))
    params = dict(route=2, code7=f"{c7.name}=[[{c7.n},{c7.k}]]",
                  code13=f"{c13.name}=[[{c13.n},{c13.k}]]", l=l, p=p, p_init=p_init,
                  rounds13=rounds13, check="catm3z+bc7flags", design="CATM3_Z", schedule="cat",
                  latency_steps=0, rounds7=1, check_body_steps=plan.B, n_cat=n_cat,
                  cat_qubits=list(plan.cat), cat_roots=dict(plan.roots),
                  cat_pairs=[list(x) for x in plan.pairs],
                  cat_ops_t=[plan.first_t, plan.last_t],
                  n_check_detectors=3 + len(plan.mz_keys), n_zflags=0, n_partners=0,
                  check_steps=sum(x.startswith("check:") for x in labels),
                  n_feedforward_paulis=n_ff, n_flag_detectors=n_flag_det,
                  bc7_flags=dict(preset=flags, x_checks=list(fspec.x_checks), z_checks=list(fspec.z_checks),
                                 window=list(fspec.window), n_flags=fspec.n_flags, flag_qubits=fq),
                  gates=GATES[version], postselect_layers=POSTSELECT_LAYERS,
                  num_layers=rounds13 + 3, num_steps=tl.num_steps, step_labels=labels,
                  ref_frame="abs" if version == "stim_ref" else None,
                  ref_coupling=ref_coupling,
                  noise=noise, noise_model=noise_model(noise))
    sc = SwitchCircuit(circuit=circ, version=version, postselect_mask=layer <= POSTSELECT_LAYERS,
                       detector_layer=layer, detector_basis=basis, observables=list(tl.obs_desc),
                       num_detectors=len(layer), num_observables=len(tl.obs_desc), num_qubits=nq,
                       num_measurements=tl.num_measurements, params=params)
    return sc, roles, sched
