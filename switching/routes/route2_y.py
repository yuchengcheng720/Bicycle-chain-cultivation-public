"""Route-2 |Y⟩-version circuit (the implementation of build_route2(target="Y", …)).

  · The circuit is fully Clifford: the input block is the S surrogate (SPP Z̄ gives |+ī⟩, Ȳ = +1, matching the
    stage-1 output after the S↔S_DAG swap), so stim already computes the exact |Y⟩-version result — no
    clifft/magna needed. Only version="stim" (reads Ȳ13, 10 observables) and "stim_ref" (the 4ℓ-bit absolute
    frame) are supported.
  · The check = core/double_check_y.py's H3p2 (two whole trees + two half trees, all S in the head slot, a
    3-step body, 332 qubits + 10 stim_ref reference qubits).
  · Failure rule: per ring w_r = x_r ⊕ z_r (X̄ and Z̄ residuals count as failure; Ȳ is trivial for |Y⟩).
Step order: input
(noiseless) → BC7 reset step → 8 CX layers (cat preparation in parallel in layers 4–8) → BC7 measurement step
(head slot: all data S, split) → noiseless X/Z feedforward (CY when X lands on data already past S) → check
body B = 3 steps (last step in parallel: Bell a RX, b R) → BC13 round-1 reset step (Bell CX(a→b); tail slot:
all data S†, merge) → BC13 round-1 CX/measurement steps (parallel merge, child MZ, root MX) → BC13 rounds 2..
→ noiseless final MPP → noiseless readout. Detector layers: 1 = the first-layer anchor, 2 = the check (4 root
combinations + the merged MZ), 3 = the BC13 round-1 junction anchor, 4.. between-round differences;
hard-postselection layers ≤ 3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.boundaries import final_mpp, input_blocks_route2, readout_route2  # noqa: E402
from core.detectors import emit_anchor, emit_diff, junction_anchor  # noqa: E402
from core.double_check_y import Y_CHECKS, emit_cat_detectors_y, emit_feedforward_y, plan_y, y_ref_coupling  # noqa: E402
from core.rounds import syndrome_round  # noqa: E402
from core.timeline import SwitchCircuit, Timeline  # noqa: E402

#: the Y version has only the two S-surrogate versions (fully Clifford; no clifft/magna needed)
Y_VERSIONS = ("stim", "stim_ref")
POSTSELECT_LAYERS_Y = 3
GATES_Y = ("S", "S_DAG")


def build_route2_y(p: float, p_init: float, l: int, rounds13: int, version: str, coords: bool,
                   check: str = "H3p2", noise: str = "uniform") -> SwitchCircuit:
    """Route-2 Y version (parameter checking is done by routes.route2.build_route2; this only re-checks
    version/check/ℓ)."""
    from routes.route2 import catm3z_context, noise_model
    if version not in Y_VERSIONS:
        raise ValueError(f"target='Y' supports only versions {Y_VERSIONS} (the |Y⟩ version is fully Clifford, stim is exact; clifft is unsupported)")
    if check not in Y_CHECKS:
        raise ValueError(f"the target='Y' check must be one of {Y_CHECKS}")
    if l != 5 or rounds13 < 1:
        raise ValueError("target='Y' supports only ℓ=5 and rounds13 ≥ 1")
    ctx = catm3z_context(l)
    c7, c13, bell, lay7, lay13, pbase, D1, gf = (ctx[k] for k in ("c7", "c13", "bell", "lay7", "lay13", "pbase",
                                                                  "D1", "gf"))
    plan = plan_y(c7, lay7, pbase, check)
    k13 = c13.nchk
    n_cat = len(plan.cat)
    nref = 2 * l if version == "stim_ref" else 0
    refs = [pbase + n_cat + k for k in range(nref)]
    nq = pbase + n_cat + nref
    cat = set(plan.cat)
    tl = Timeline(p, quiet=refs, coords=coords, noise=noise)
    labels: list[str] = []
    out: dict = {}

    m0 = input_blocks_route2(tl, lay7, version, refs, p_init, "abs")
    t_c, cpl, cpl_desc = (y_ref_coupling(plan, refs) if version == "stim_ref" else (None, None, None))

    def cslot(t):
        base = plan.slot(t, GATES_Y, out)
        if cpl is None or t != t_c:
            return base
        return lambda s: (base(s) if base is not None else None, cpl(s))

    r7 = syndrome_round(tl, lay7, measure_slot=cslot(0), step_slot=lambda i: cslot(i - 9) if i <= 8 else None,
                        slot_qubits=cat)
    labels += ["bc7:reset"] + [f"bc7:cx{t + 1}" for t in range(8)] + ["bc7:meas"]
    for typ in ("X", "Z"):
        emit_anchor(tl, D1, r7[typ], 1, typ)
    s_done = {q for q, t in plan.tT.items() if t == 0}
    n_ff = emit_feedforward_y(tl, lay7, gf, r7, s_done)
    a_ids, b_ids = [a for a, _ in bell], [b for _, b in bell]

    def bell_prep(s):
        s.reset("X", a_ids)
        s.reset("Z", b_ids)

    for k in range(1, plan.B + 1):
        tl.run_step(cslot(k), bell_prep if k == plan.B else None)
        labels.append(f"check:cat{k}")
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
                                 step_slot=lambda i: cslot(plan.B + 1 + i) if i >= 1 else None, slot_qubits=cat)
        else:
            rec = syndrome_round(tl, lay13)
        labels += [f"bc13r{r}:reset"] + [f"bc13r{r}:cx{t + 1}" for t in range(8)] + [f"bc13r{r}:meas"]
        if r == 1:
            emit_cat_detectors_y(tl, plan, out, 2, m0)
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

    import stim
    text = tl.text()
    layer, basis = tl.detector_layer, tl.detector_basis
    circ = stim.Circuit(text)
    assert circ.num_detectors == len(layer) and circ.num_observables == len(tl.obs_desc)
    assert circ.num_qubits <= nq
    assert len(labels) == tl.num_steps
    ref_coupling = None if cpl is None else dict(step_label=labels[t_c + 9], t=t_c, trees=cpl_desc, refs=list(refs))
    return SwitchCircuit(circuit=circ, version=version, postselect_mask=layer <= POSTSELECT_LAYERS_Y,
                         detector_layer=layer, detector_basis=basis, observables=list(tl.obs_desc),
                         num_detectors=len(layer), num_observables=len(tl.obs_desc), num_qubits=nq,
                         num_measurements=tl.num_measurements,
                         params=dict(route=2, target="Y", code7=f"{c7.name}=[[{c7.n},{c7.k}]]",
                                     code13=f"{c13.name}=[[{c13.n},{c13.k}]]", l=l, p=p, p_init=p_init,
                                     rounds13=rounds13, check=check, design=check, schedule="cat",
                                     latency_steps=0, rounds7=1, check_body_steps=plan.B, n_cat=n_cat,
                                     cat_qubits=list(plan.cat), cat_roots=dict(plan.roots), cat_trees=list(plan.TR),
                                     cat_groups=[list(x) for x in plan.pairs],
                                     root_dets=[list(d) for d in plan.dets],
                                     cat_ops_t=[plan.first_t, plan.last_t],
                                     n_check_detectors=len(plan.dets) + len(plan.mz_keys), n_zflags=0, n_partners=0,
                                     check_steps=sum(x.startswith("check:") for x in labels),
                                     n_feedforward_paulis=n_ff, check_roles=dict(plan.roles),
                                     gates=GATES_Y, postselect_layers=POSTSELECT_LAYERS_Y,
                                     num_layers=rounds13 + 3, num_steps=tl.num_steps, step_labels=labels,
                                     ref_frame="abs" if version == "stim_ref" else None, ref_coupling=ref_coupling,
                                     failure_rule="per ring w_r = x_r xor z_r (Xbar/Zbar residual fail, Ybar trivial)",
                                     noise=noise, noise_model=noise_model(noise)))
