"""Route 2 (gigaquop): 2ℓ Steane T̄ blocks → one BC(ℓ,7) round → sign feedforward → the global H_XY double
check → Bell pairs added → BC(ℓ,13) for rounds13 noisy rounds + one noiseless final round (defaults ℓ=5,
rounds13=7).

Current default: check="catm3z" = the three-cat-tree CATM3_Z (core/double_check.py section 8; _build_catm3z).
  Physical qubits: BC13 data 0..26ℓ−1, X ancillas 26ℓ..39ℓ−1, Z ancillas 39ℓ..52ℓ−1 (the BC7 round reuses
  the first 7ℓ of each), cat qubits 52ℓ..52ℓ+21ℓ−1 (ℓ=5: 260..364, 365 qubits in total; worker numbers
  k = 3·pair number + tree number); the stim_ref version's reference qubits follow (noiseless).
  Step sequence: input (noiseless) → BC7 reset step (= the input wait step) → 8 CX layers (cat preparation
  R/RX/CX in parallel in layers 4–8, touching only cat qubits) → BC7 measurement step (head slot: the data T
  untouched by the X feedforward, the last few cat splits) → noiseless X/Z feedforward → the check body, 4
  steps (the feeding CXs (worker→data), the g-class data T, the early merges; the last step in parallel takes
  the Bell a RX, b R) → BC13 round-1 reset step (Bell CX(a→b); tail slot: the whole data T†, the merge) → the
  BC13 round-1 CX steps and measurement step (parallel merge CXs, child MZ, root MX, touching only cat
  qubits) → BC13 rounds 2.. → noiseless final MPP → noiseless readout.
  The check has no X frame and no classically controlled X (only the BC7 round's own X/Z feedforward
  remains). Detector layers: 1 = the first-layer anchor I₁; 2 = the check (the three basis-X root
  combinations A, B⊕A, C⊕B + 102 basis-Z merged MZ, 105 in total); 3 = the BC13 round-1 junction anchor I₂;
  4.. as below. Hard-postselection layers ≤ 3.
  The generated circuits (coords=False, p=1e-3, default p_init) are pinned by md5 in
  tests/test_route2_catm3z.py.
The following covers the non-default check variants (check must be passed explicitly):

Physical qubit assignment: BC13 data 0..26ℓ−1 (the BC7 data at the embedding positions cols,
j ↦ S_β·j + C_β; the other 12ℓ are the Bell pairs a/b); BC13 X ancillas 26ℓ..39ℓ−1, Z ancillas
39ℓ..52ℓ−1 (the BC7 round reuses their first 7ℓ); partners 52ℓ..52ℓ+14ℓ−2; the stim_ref version's
reference qubits follow (noiseless).
Step sequence (the same for the three versions; Timeline adds the idling automatically):
  input (noiseless) → BC7 reset step (= the input wait step, data idle once) → 8 CX layers → BC7 measurement
  step → noiseless feedforward (classically controlled Paulis, no step) → latency_steps pure idle steps
  → double check (schedule="sync": 2h+6 steps, the last step data T† ∥ partner MX ∥ Bell a RX, b R;
    schedule="jit": the head-slot T/RX merged into the BC7 measurement step (ℓ=5), body F0+2h+3 steps, the
    tail-slot T†/MX merged into the BC13 round-1 reset step, the Bell a/b resets in the body's last step; see
    core/double_check.jit_schedule;
    schedule="pipe" (the non-default variants' default): the dual-accumulator pipeline, ℓ=5 body 14 steps; see
    core/double_check.pipe_schedule)
  → BC13 round-1 reset step (Bell CX(a→b); BC13 ancilla resets; the jit tail slot) → 8 CX layers →
  measurement step → BC13 rounds 2.. → noiseless final MPP → noiseless readout.
Detector layers: 1 = the BC7 round's first-layer anchor I₁; 2 = the check (roots + partner flags);
3 = the BC13 round-1 junction anchor I₂ (4ℓ+4 rows per type when 5∣ℓ); 4..rounds13+2 = BC13 between-round
differences; rounds13+3 = the terminal difference. Hard postselection: postselect_mask = layers ≤ 3.
Check variants (parameter check, details in the core/double_check.py module header):
  "catm3z" (default): see above.
  "single": the unflagged single sandwich (circuit hash pinned in the tests; the sync/jit schedules pair
    only with it or the sync variants below, and must be passed explicitly).
  "zflag": the sync Chan-style Z flags; not used by the formal batches.
  "seq2"/"seq2b": the two sequential sandwich checks (sync only; not competitive, not used by the formal
    batches).
The p_init default P_INIT_STEANE_CULTIVATION is defined in routes/route1.py (= 3.356e-7, the stage-1 formal
batch's kept_err; P_INIT_STEANE_CULTIVATION_LEGACY = 8.88e-7 is used only by tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.boundaries import REF_FRAMES, VERSIONS2, final_mpp, input_blocks_route2, readout_route2, ref_coupler  # noqa: E402
from core.codes import M7, M13, BCCode, embedding  # noqa: E402
from core.detectors import anchor_basis, emit_anchor, emit_diff, junction_anchor  # noqa: E402
from core.double_check import (CHECKS, MERGES, SCHEDULES, TREES, apply_ops, cat_summary, double_check,  # noqa: E402
                               double_check_jit, emit_cat_detectors, emit_check_detectors, emit_feedforward,
                               emit_seq_detectors, ff_x_support, finish_partners, gauge_fix, jit_ring_perm,
                               jit_schedule, pipe_schedule, plan_cat, plan_check, plan_pipe, plan_seq, plan_zflags,
                               seq_check, emit_zflag_detectors, PIPE_ZFLAG_AVOID, cat_ref_coupling,
                               sched_ref_coupling)
from core.rounds import SyndromeLayout, syndrome_round  # noqa: E402
from core.flag_rounds import emit_flag_detectors, flagged_syndrome_round, resolve_spec  # noqa: E402
from core.timeline import SwitchCircuit, Timeline  # noqa: E402
# p_init default: the stage-1 kept_err, defined only in routes/route1.py (3.356e-7, the zflag + rescheduling
# 1e10 formal batch). Re-exported here so routes.route2.P_INIT_STEANE_CULTIVATION stays importable.
from routes.route1 import P_INIT_STEANE_CULTIVATION  # noqa: E402,F401

#: noise model (core/timeline.Timeline's noise): "uniform" only
NOISES = ("uniform",)
TARGETS = ("T", "Y")                     # target magic state (Y is implemented in routes/route2_y.py)
POSTSELECT_LAYERS = 3                    # three hard-postselection layers: the BC7 round, the check, the BC13 first round
GATES = {"clifft": ("T", "T_DAG"), "stim": ("S", "S_DAG"), "stim_ref": ("S", "S_DAG")}
_ABLATIONS = (None, "no_ff_v2anchor")    # negative control only (the name is an identifier): drop the feedforward and additionally let I₂ reference the BC7 records (still deterministic under the S surrogate)


def noise_model(noise: str) -> str:
    """params["noise_model"]: for uniform, the fixed production label returned below — a runtime data string
    written into the manifest and kept verbatim (byte-for-byte) for cross-run comparability."""
    if noise == "uniform":
        return "switching 2026-10-18"
    raise ValueError(f"noise must be one of {NOISES}, got {noise!r}")


def build_route2(p: float = 1e-3, p_init: float | None = None, l: int = 5, rounds13: int = 7,
                 tree: str = "ring", latency_steps: int = 0, version: str = "clifft", coords: bool = True,
                 ring_order: tuple[int, ...] = tuple(range(7)), schedule: str | None = None,
                 check: str | None = None, check_merge: str = "none", rounds7: int = 1,
                 _ablate: str | None = None, bc7_flags=None, _ref_frame: str = "abs",
                 target: str = "T", noise: str = "uniform") -> SwitchCircuit:
    """The route-2 circuit. version: "clifft" (true T, returns the text), "stim" (S surrogate, |+ī> input,
    reads Ȳ_r), "stim_ref" (S surrogate, reference-qubit Bell pairs + noiseless ∏(Ȳ X_R) + a noiseless
    CX from the check's collection qubits to the reference qubits; 4ℓ absolute-frame observables, every
    residual logical visible, for DEM enumeration; see core/boundaries.py "route-2 boundaries").
    The absolute frame (default _ref_frame="abs") supports only catm3z (the three merge roots) and
    single+pipe (r1, r2); for single+sync/jit, zflag and seq2b the collection qubits are the data themselves
    (measured, reset, reused) and a noiseless coupling would destroy c_r; seq2's tree folds the whole 𝒜
    parity onto one data bit, where a single X is recorded as a global c flip under the S surrogate but is
    trivial under a true T — these raise ValueError for abs.
    _ref_frame="rel": stim_ref without the reference-qubit completion (no coupling, m0 = ∏Ȳ random, the
    4ℓ−1-bit relative frame modulo ∏Ȳ; circuit hash pinned in the tests); used by checks/twin_gate for
    comparison, by the non-default variants and by checks/route2_verify.
    check="catm3z" (default): the three-cat-tree CATM3_Z with its own schedule (see the module header and
    core/double_check.py section 8); in that case tree, schedule, latency_steps, ring_order, check_merge,
    rounds7, bc7_flags and _ablate must stay at their defaults (else ValueError), and ℓ supports only 5 (the
    bad-pair table and the reference circuits exist only for ℓ=5). The remaining parameters matter only for
    the non-default variants (check="single" etc. passed explicitly); schedule default None ⇒ those variants
    take "pipe" (their default).
    tree: the check tree ("ring" ring-layered / "flat" one overall binomial tree); latency_steps: the number
    of pure idle steps between the BC7 measurement step and the check's front-gate layer.
    schedule: "sync" (all T∥RX → cxA1 → tree → … → cxA2 → T†∥MX, 2h+6 steps) /
    "jit" (the same tree joined as late as possible, every partner and data qubit entering and leaving
    just-in-time, the head and tail slots merged into the BC7 measurement step and the BC13 round-1 reset
    step; see core/double_check.jit_schedule) / "pipe" (the dual-accumulator r1/r2 pipeline, ℓ=5 body 14
    steps, the fewest idles, the non-default variants' default — retention ≈ 1.86× jit at the cost of a 2.7×
    larger weight-4 logical probability P4 (checks/route2_verify task e3) and a 1.38× larger check miss
    coefficient c′ (task e4); see pipe_schedule).
    check: the check structure. "catm3z" (default, see above) / "single" (the unflagged single sandwich,
    circuit hash pinned in the tests; sync/jit require check="single" explicitly) /
    "seq2" (two independent T sandwiches checking in sequence, each measuring only its new root's parity) /
    "seq2b" (two sandwiches, each keeping root + partners) / "zflag" (the single sandwich plus Chan et al.
    arXiv:2609.17706-style Z flags: one |0⟩ flag per "parent → internal child" edge of the tree; see
    core/double_check.ZFlagPlan; not used by the formal batches);
    seq2/seq2b/zflag support only schedule="sync".
    check_merge: "none" (T†, T emitted between the two sandwiches) / "merge" (T†·T cancels, no gate). See
    core/double_check.py section 5.
    rounds7: the number of BC(ℓ,7) stabilizer rounds before the check (default 1). Round 1
    yields the first-layer anchor; rounds 2.. are differenced per check against the previous round, all these
    detectors recorded in layer 1 (hard postselection; indices continue after the first-layer anchor); the
    sign feedforward uses the last round's records (identical across rounds in the absence of faults); the
    pipe/jit head slot merges into the last round's measurement step.

    target: "T" (default; everything above) / "Y" (the |Y⟩
    version, routes/route2_y.py). p_init=None ⇒ taken per target from routes.route1.p_init_default (T
    3.356e-7, Y 1.409e-7); check=None ⇒ T takes "catm3z", Y takes "H3p2". Y supports only the versions
    "stim"/"stim_ref" (fully Clifford; "clifft" raises ValueError), check "H3p2", ℓ=5; the other
    non-default-variant parameters must stay at their defaults.

    noise: the noise model; only "uniform" (default) — any
    other value raises ValueError. Recorded in params as noise and noise_model."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    noise = "uniform" if noise is None else noise
    if noise not in NOISES:
        raise ValueError(f"noise must be one of {NOISES}")
    if target == "Y":
        from routes.route1 import p_init_default
        from routes.route2_y import Y_VERSIONS, build_route2_y
        if version not in Y_VERSIONS:
            raise ValueError(f"target='Y' supports only versions {Y_VERSIONS} (the |Y⟩ version is fully Clifford, stim is exact; clifft is unsupported)")
        if (tree != "ring" or schedule is not None or latency_steps != 0 or tuple(ring_order) != tuple(range(7))
                or check_merge != "none" or rounds7 != 1 or bc7_flags is not None or _ablate is not None
                or _ref_frame != "abs"):
            raise ValueError("target='Y' carries its own schedule: tree/schedule/latency_steps/ring_order/check_merge/rounds7/"
                             "bc7_flags/_ablate/_ref_frame must stay at their defaults")
        return build_route2_y(p, p_init_default("Y", noise) if p_init is None else p_init, l, rounds13, version, coords,
                              "H3p2" if check is None else check, noise=noise)
    if p_init is None:
        from routes.route1 import p_init_default
        p_init = p_init_default("T", noise)
    if check is None:
        check = "catm3z"
    if version not in VERSIONS2:
        raise ValueError(f"version must be one of {VERSIONS2}")
    if _ref_frame not in REF_FRAMES or (_ref_frame != "abs" and version != "stim_ref"):
        raise ValueError(f"_ref_frame must be one of {REF_FRAMES}, and 'rel' is meaningful only for stim_ref")
    if check == "catm3z":
        if (tree != "ring" or schedule is not None or latency_steps != 0 or tuple(ring_order) != tuple(range(7))
                or check_merge != "none" or rounds7 != 1 or bc7_flags is not None or _ablate is not None):
            raise ValueError("check='catm3z' carries its own schedule: tree/schedule/latency_steps/ring_order/check_merge/rounds7/"
                             "bc7_flags/_ablate must stay at their defaults")
        if l != 5 or rounds13 < 1:
            raise ValueError("check='catm3z' supports only ℓ=5 and rounds13 ≥ 1")
        return _build_catm3z(p, p_init, l, rounds13, version, coords, _ref_frame, noise)
    if schedule is None:
        schedule = "pipe"
    if (tree not in TREES or schedule not in SCHEDULES or rounds13 < 1 or latency_steps < 0 or _ablate not in _ABLATIONS
            or rounds7 < 1 or (bc7_flags is not None and rounds7 != 1)):
        raise ValueError("parameter out of range")
    if check not in CHECKS or check_merge not in MERGES:
        raise ValueError(f"check must be one of {CHECKS}, check_merge must be one of {MERGES}")
    if check != "single" and schedule != "sync":
        raise ValueError(f"check={check!r} is currently implemented only for schedule='sync'")
    if version == "stim_ref" and _ref_frame == "abs" and not (check == "single" and schedule == "pipe"):
        raise ValueError(f"the stim_ref absolute frame does not support check={check!r}, schedule={schedule!r} "
                         "(the collection qubits of sync/jit/zflag/seq2b are the data themselves, measured then reset and "
                         "reused, and a noiseless coupling would destroy c_r; seq2's tree folds the whole 𝒜 parity onto one "
                         "data bit, where an X is recorded as a global c flip under the S surrogate but is trivial under a "
                         "true T — a weight-1 mislabel); these variants work only with the relative frame _ref_frame='rel'")
    c7, c13 = BCCode(l, M7), BCCode(l, M13)
    n13, k7, k13 = c13.n, c7.nchk, c13.nchk
    cols, bell = embedding(l)
    xanc = [n13 + c for c in range(k13)]
    zanc = [n13 + k13 + c for c in range(k13)]
    lay7 = SyndromeLayout(c7, data=[int(x) for x in cols], xanc=xanc[:k7], zanc=zanc[:k7])
    lay13 = SyndromeLayout(c13, data=list(range(n13)), xanc=xanc, zanc=zanc)
    pbase = n13 + 2 * k13
    nref = 2 * l if version == "stim_ref" else 0
    zfp = None
    if check == "zflag":
        zplan = plan_check(c7, lay7, tree, pbase, ring_order)
        zfp = plan_zflags(zplan, pbase + c7.n - 1)
        nchk = c7.n - 1 + len(zfp.flags)       # partners + flags
    else:
        nchk = {"single": c7.n - 1, "seq2": 2, "seq2b": 2 * (c7.n - 1)}[check]   # check ancillas (partners / seq2 roots)
    refs = [pbase + nchk + k for k in range(nref)]
    acc = pbase + nchk + nref                # pipe's accumulator r1 (placed after the reference qubits)
    nq = acc + (schedule == "pipe")
    tl = Timeline(p, quiet=refs, coords=coords, noise=noise)
    labels: list[str] = []

    m0 = input_blocks_route2(tl, lay7, version, refs, p_init, _ref_frame)
    cpl = ref_coupler(refs) if version == "stim_ref" and _ref_frame == "abs" else None
    D1 = anchor_basis(c7.H, c7.steane_stabilizer_vectors())
    gf = gauge_fix(c7, D1)
    out: dict = {}
    seq_plans = None
    if check == "seq2":
        seq_plans = [plan_seq(c7, lay7, tree, pbase + i, ring_order) for i in range(2)]
        plan = seq_plans[0]
        sched = head = None
    elif check == "seq2b":
        seq_plans = [plan_check(c7, lay7, tree, pbase + i * (c7.n - 1), ring_order) for i in range(2)]
        plan = seq_plans[0]
        sched = head = None
    elif check == "zflag":
        plan = zplan
        sched = head = None
    elif schedule == "sync":
        plan = plan_check(c7, lay7, tree, pbase, ring_order)
        sched = head = None
    elif schedule == "pipe":
        ff_free = set(range(c7.n)) - ff_x_support(gf)
        plan = plan_pipe(c7, lay7, pbase, acc, ff_free, ring_order, tree)
        sched = pipe_schedule(plan, lay7, ff_free)

        def head(s):
            apply_ops(s, sched.ops[0], GATES[version], out)
    else:
        ff_free = set(range(c7.n)) - ff_x_support(gf)
        perm = jit_ring_perm(c7, lay7, tree, pbase, ring_order, ff_free)
        plan = plan_check(c7, lay7, tree, pbase, ring_order, layering="alap", ring_perm=perm)
        sched = jit_schedule(plan, lay7, ff_free)

        def head(s):
            apply_ops(s, sched.ops[0], GATES[version], out)

    # ---- one BC7 round (its reset step = the input wait step) + the first-layer anchor ----
    if bc7_flags is None:
        r7 = syndrome_round(tl, lay7, measure_slot=head if latency_steps == 0 and rounds7 == 1 else None)
        labels += ["bc7:reset"] + [f"bc7:cx{t + 1}" for t in range(8)] + ["bc7:meas"]
    else:                                          # switching-round flags (core/flag_rounds; the flags use BC13 ancillas not yet active)
        fspec = resolve_spec(bc7_flags, l)
        r7, fl_labels = flagged_syndrome_round(tl, lay7, fspec, xanc[k7:] + zanc[k7:],
                                               measure_slot=head if latency_steps == 0 else None)
        labels += fl_labels
    for typ in ("X", "Z"):
        emit_anchor(tl, D1, r7[typ], 1, typ)
    if bc7_flags is not None:
        emit_flag_detectors(tl, r7, 1, len(D1))
    for r in range(2, rounds7 + 1):                # extra BC7 rounds before the check: per-check differences, recorded in layer 1
        rec7 = syndrome_round(tl, lay7, measure_slot=head if latency_steps == 0 and r == rounds7 else None)
        labels += [f"bc7r{r}:reset"] + [f"bc7r{r}:cx{t + 1}" for t in range(8)] + [f"bc7r{r}:meas"]
        for typ in ("X", "Z"):
            for c in range(k7):
                tl.detector([rec7[typ][c], r7[typ][c]], 1, typ, len(D1) + (r - 2) * k7 + c)
        r7 = rec7
    n_ff = 0 if _ablate == "no_ff_v2anchor" else emit_feedforward(tl, lay7, gf, r7)
    for i in range(latency_steps):
        tl.run_step(head if i == latency_steps - 1 else None)
        labels.append("latency")

    # ---- double check (last step in parallel: Bell a-bit RX, b-bit R) ----
    a_ids, b_ids = [a for a, _ in bell], [b for _, b in bell]

    def bell_prep(s):
        s.reset("X", a_ids)
        s.reset("Z", b_ids)

    if seq_plans is not None:
        out = seq_check(tl, lay7, seq_plans, GATES[version], merge=check_merge, last_slot=bell_prep, labels=labels,
                        root_kick_rec=m0)
        emit_seq_detectors(tl, seq_plans, out, 2, m0)
    elif zfp is not None and check == "zflag":
        out = double_check(tl, lay7, plan, GATES[version], last_slot=bell_prep, labels=labels, root_kick_rec=m0,
                           zflags=zfp)
        emit_check_detectors(tl, plan, out, 2, m0)
        emit_zflag_detectors(tl, out, 2, 1 + len(out["partners"]))
    elif sched is None:
        out = double_check(tl, lay7, plan, GATES[version], last_slot=bell_prep, labels=labels, root_kick_rec=m0)
        emit_check_detectors(tl, plan, out, 2, m0)
    else:
        double_check_jit(tl, sched, GATES[version], out, last_slot=bell_prep, labels=labels, root_kick_rec=m0,
                         ref_coupler=cpl)

        def tail(s):
            apply_ops(s, sched.ops[sched.B + 1], GATES[version], out)

    # ---- BC13: the round-1 reset step takes the Bell CX(a→b) in parallel; junction anchor I₂ ----
    J = junction_anchor(l)
    prev = None
    for r in range(1, rounds13 + 1):
        slot = None
        if r == 1:
            def slot(s):
                s.cx(bell)
                if sched is not None:
                    tail(s)
        rec = syndrome_round(tl, lay13, reset_slot=slot)
        labels += [f"bc13r{r}:reset"] + [f"bc13r{r}:cx{t + 1}" for t in range(8)] + [f"bc13r{r}:meas"]
        if r == 1 and sched is not None:
            emit_check_detectors(tl, plan, finish_partners(sched, out), 2, m0)
        for typ in ("X", "Z"):
            if r == 1:
                for i, row in enumerate(J):
                    recs = [rec[typ][c] for c in np.nonzero(row[:k13])[0]]
                    if _ablate == "no_ff_v2anchor":
                        recs += [r7[typ][c] for c in np.nonzero(row[k13:k13 + k7])[0]]
                    tl.detector(recs, 3, typ, i)
            else:
                emit_diff(tl, rec[typ], prev[typ], r + 2, typ)
        prev = rec
    for typ in ("X", "Z"):
        emit_diff(tl, final_mpp(tl, lay13, typ), prev[typ], rounds13 + 3, typ)
    readout_route2(tl, lay13, version, refs, _ref_frame)

    text = tl.text()
    layer, basis = tl.detector_layer, tl.detector_basis
    if version == "clifft":
        circ = text
    else:
        import stim
        circ = stim.Circuit(text)
        assert circ.num_detectors == len(layer) and circ.num_observables == len(tl.obs_desc)
    assert len(labels) == tl.num_steps
    if cpl is None:
        ref_coupling = None
    elif sched is not None:
        kc, qc = sched_ref_coupling(sched)
        ref_coupling = dict(step_label=labels[labels.index(sched.labels[0]) + kc - 1], qubits=list(qc), refs=list(refs))
    if check == "seq2":
        check_roles = {seq_plans[0].anc: "root1", seq_plans[1].anc: "root2"}
    elif check == "seq2b":
        check_roles = {q: f"p{i + 1}" for i, pl in enumerate(seq_plans) for q in pl.partner.values()}
    elif check == "zflag":
        check_roles = {f: "zflag" for f in zfp.flags}
    else:
        check_roles = {}
    return SwitchCircuit(circuit=circ, version=version, postselect_mask=layer <= POSTSELECT_LAYERS,
                         detector_layer=layer, detector_basis=basis, observables=list(tl.obs_desc),
                         num_detectors=len(layer), num_observables=len(tl.obs_desc), num_qubits=nq,
                         num_measurements=tl.num_measurements,
                         params=dict(route=2, code7=f"{c7.name}=[[{c7.n},{c7.k}]]",
                                     code13=f"{c13.name}=[[{c13.n},{c13.k}]]", l=l, p=p, p_init=p_init,
                                     rounds13=rounds13, tree=tree, tree_depth=plan.depth, latency_steps=latency_steps,
                                     schedule=schedule, ring_perm=list(plan.ring_perm),
                                     accumulators=[acc, plan.partner[plan.root]] if schedule == "pipe" else [],
                                     pipe_subtrees=[f"{t['kind']}{t['k'] if isinstance(t['k'], int) else len(t['k'])}@{t['s']}"
                                                    for t in plan.subtrees]
                                     if schedule == "pipe" else [],
                                     check_steps=sum(x.startswith(("check:", "check1:", "check2:")) for x in labels),
                                     n_partners=(0 if check == "seq2" else
                                                 sum(len(x.partner) for x in seq_plans) if check == "seq2b" else
                                                 len(plan.partner)),
                                     n_feedforward_paulis=n_ff, check=check, check_merge=check_merge, rounds7=rounds7,
                                     n_zflags=len(zfp.flags) if zfp is not None else 0,
                                     zflag_extra_layers=0 if zfp is None else 2 * len(zfp.extra),
                                     check_roles=check_roles,
                                     gates=GATES[version], postselect_layers=POSTSELECT_LAYERS,
                                     num_layers=rounds13 + 3, num_steps=tl.num_steps, step_labels=labels,
                                     ring_order=list(ring_order), ablate=_ablate,
                                     ref_frame=_ref_frame if version == "stim_ref" else None, ref_coupling=ref_coupling,
                                     noise=noise, noise_model=noise_model(noise),
                                     **({} if bc7_flags is None else dict(
                                         bc7_flags=dict(x_checks=list(fspec.x_checks), z_checks=list(fspec.z_checks),
                                                        window=list(fspec.window), n_flags=fspec.n_flags,
                                                        flag_qubits=(xanc[k7:] + zanc[k7:])[:fspec.n_flags])))))


def catm3z_context(l: int = 5) -> dict:
    """The code, layouts and cat schedule table for check="catm3z" (shared by _build_catm3z and the
    proofs/audits under checks/catm3z/)."""
    c7, c13 = BCCode(l, M7), BCCode(l, M13)
    n13, k7, k13 = c13.n, c7.nchk, c13.nchk
    cols, bell = embedding(l)
    xanc = [n13 + c for c in range(k13)]
    zanc = [n13 + k13 + c for c in range(k13)]
    lay7 = SyndromeLayout(c7, data=[int(x) for x in cols], xanc=xanc[:k7], zanc=zanc[:k7])
    lay13 = SyndromeLayout(c13, data=list(range(n13)), xanc=xanc, zanc=zanc)
    pbase = n13 + 2 * k13
    D1 = anchor_basis(c7.H, c7.steane_stabilizer_vectors())
    gf = gauge_fix(c7, D1)
    ff_free = set(range(c7.n)) - ff_x_support(gf)
    plan = plan_cat(c7, lay7, ff_free, pbase, PIPE_ZFLAG_AVOID.get(l, frozenset()))
    return dict(c7=c7, c13=c13, cols=cols, bell=bell, lay7=lay7, lay13=lay13, pbase=pbase, D1=D1, gf=gf,
                ff_free=ff_free, plan=plan)


def catm3z_roles(ctx: dict) -> dict:
    """Physical qubit → role: data "d7:<in-code index>:r<ring>", Bell "bell_a"/"bell_b", BC13 ancillas
    "xanc"/"zanc", cat qubits "acc<tree>[_root]" (the base roles plus the cat roles; used by the checks/catm3z
    check-segment filtering and the noise audit)."""
    c7, c13 = ctx["c7"], ctx["c13"]
    ring_of = {q: i for i, d in enumerate(c7.rings()) for q in c7.ring_qubits(d)}
    out = {}
    for q, c in enumerate(ctx["cols"]):
        out[int(c)] = f"d7:{q}:r{ring_of[q]}"
    for a_, b_ in ctx["bell"]:
        out[int(a_)], out[int(b_)] = "bell_a", "bell_b"
    n13, k13 = c13.n, c13.nchk
    for c in range(k13):
        out[n13 + c] = "xanc"
        out[n13 + k13 + c] = "zanc"
    out.update(ctx["plan"].roles)
    return out


def _build_catm3z(p: float, p_init: float, l: int, rounds13: int, version: str, coords: bool,
                 ref_frame: str = "abs", noise: str = "uniform") -> SwitchCircuit:
    """check="catm3z": the three-cat-tree CATM3_Z (the route-2 formal check circuit). The step order is
    the schedule table of core/double_check.py (CatPlan); the generated circuits are pinned by md5 in
    tests/test_route2_catm3z.py."""
    ctx = catm3z_context(l)
    c7, c13, bell, lay7, lay13, pbase, D1, gf, plan = (ctx[k] for k in ("c7", "c13", "bell", "lay7", "lay13", "pbase",
                                                                        "D1", "gf", "plan"))
    k13 = c13.nchk
    n_cat = len(plan.cat)
    nref = 2 * l if version == "stim_ref" else 0
    refs = [pbase + n_cat + k for k in range(nref)]
    nq = pbase + n_cat + nref
    gates = GATES[version]
    cat = set(plan.cat)
    tl = Timeline(p, quiet=refs, coords=coords, noise=noise)
    labels: list[str] = []
    out: dict = {}

    m0 = input_blocks_route2(tl, lay7, version, refs, p_init, ref_frame)
    # stim_ref absolute frame: at step t_c (all three merge roots already in their cats), after that step's
    # other operations, a noiseless CX(three merge roots → all reference qubits)
    t_c, c_roots = cat_ref_coupling(plan)
    cpl = ref_coupler(refs)(c_roots) if version == "stim_ref" and ref_frame == "abs" else None

    def cslot(t):
        base = plan.slot(t, gates, out)
        if cpl is None or t != t_c:
            return base
        return lambda s: (base(s) if base is not None else None, cpl(s))

    # ---- one BC7 round: cat preparation in parallel in the CX layer 4–8 steps, the measurement step = the
    # head slot (data T, split); first-layer anchor ----
    r7 = syndrome_round(tl, lay7, measure_slot=cslot(0),
                        step_slot=lambda i: cslot(i - 9) if i <= 8 else None, slot_qubits=cat)
    labels += ["bc7:reset"] + [f"bc7:cx{t + 1}" for t in range(8)] + ["bc7:meas"]
    for typ in ("X", "Z"):
        emit_anchor(tl, D1, r7[typ], 1, typ)
    n_ff = emit_feedforward(tl, lay7, gf, r7)

    # ---- the check body's B steps (last step in parallel: Bell a-bit RX, b-bit R) ----
    a_ids, b_ids = [a for a, _ in bell], [b for _, b in bell]

    def bell_prep(s):
        s.reset("X", a_ids)
        s.reset("Z", b_ids)

    for k in range(1, plan.B + 1):
        tl.run_step(cslot(k), bell_prep if k == plan.B else None)
        labels.append(f"check:cat{k}")

    # ---- BC13: the round-1 reset step = the tail slot (Bell CX(a→b), the data T†, the merge); the round-1
    # CX/measurement steps take the merge in parallel; junction anchor I₂ ----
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
    readout_route2(tl, lay13, version, refs, ref_frame)

    text = tl.text()
    layer, basis = tl.detector_layer, tl.detector_basis
    if version == "clifft":
        circ = text
    else:
        import stim
        circ = stim.Circuit(text)
        assert circ.num_detectors == len(layer) and circ.num_observables == len(tl.obs_desc)
    assert len(labels) == tl.num_steps
    check_roles = dict(plan.roles)
    ref_coupling = None if cpl is None else dict(step_label=labels[t_c + 9], t=t_c, qubits=list(c_roots), refs=list(refs))
    return SwitchCircuit(circuit=circ, version=version, postselect_mask=layer <= POSTSELECT_LAYERS,
                         detector_layer=layer, detector_basis=basis, observables=list(tl.obs_desc),
                         num_detectors=len(layer), num_observables=len(tl.obs_desc), num_qubits=nq,
                         num_measurements=tl.num_measurements,
                         params=dict(route=2, code7=f"{c7.name}=[[{c7.n},{c7.k}]]",
                                     code13=f"{c13.name}=[[{c13.n},{c13.k}]]", l=l, p=p, p_init=p_init,
                                     rounds13=rounds13, check="catm3z", design="CATM3_Z", schedule="cat",
                                     latency_steps=0, rounds7=1, check_body_steps=plan.B, n_cat=n_cat,
                                     cat_qubits=list(plan.cat), cat_roots=dict(plan.roots),
                                     cat_pairs=[list(x) for x in plan.pairs], cat_summary=cat_summary(plan),
                                     cat_ops_t=[plan.first_t, plan.last_t],
                                     n_check_detectors=3 + len(plan.mz_keys), n_zflags=0, n_partners=0,
                                     check_steps=sum(x.startswith("check:") for x in labels),
                                     n_feedforward_paulis=n_ff, check_roles=check_roles,
                                     gates=GATES[version], postselect_layers=POSTSELECT_LAYERS,
                                     num_layers=rounds13 + 3, num_steps=tl.num_steps, step_labels=labels,
                                     ref_frame=ref_frame if version == "stim_ref" else None,
                                     ref_coupling=ref_coupling,
                                     noise=noise, noise_model=noise_model(noise)))
