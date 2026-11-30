"""Appendix E.4 figure Fig. 9: the stage-1 (Steane d=3 cultivation) formal
circuit expanded into time steps.

Data sources (read-only): the noiseless circuit of the stage-1 1e10 formal batch,
  data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019/cult_noiseless.stim
  (manifest.json pins sha256 53342d14...a505eb; zflag check + compact schedule,
  unitary injection, d = 3, basis Y), plus cult_input.clifft.txt from the same
  directory (the exact-T text actually sampled, sha256 bfcacd68...c566), which is
  used to cross-check the positions of the T gates. The script first verifies the
  sha256 of both files against the manifest; every gate, wire and detector annotation
  in the figure is read programmatically from these two files -- the circuit is never
  copied by hand.

Drawing conventions:
  * Horizontal axis = time steps. stim's k-th TICK segment (0-based) is drawn as step
    k+1; the body has 41 steps, and the 42nd segment is the trailing noise-free MPP
    readout boundary (not numbered). Gates within one step that would occlude each
    other (a CX vertical line crossing the rows of other gates) are offset into
    sub-columns; the sub-columns of one step sit on one light-grey band.
  * One wire per qubit, drawn only "after the reset, before the measurement" (qubits
    not yet prepared and already measured get no wire); a qubit reset several times is
    drawn in several segments.
  * The figure is split into two tiers: the upper tier = injection + stabilizer
    rounds (steps 1-25), the lower tier = the double check with Z flags (steps 26-41)
    + the readout; each tier lists only the qubits alive in it. The row order
    (ROW_ORDER) is a layout parameter: it minimizes the total number of sub-columns
    while leaving the circuit unchanged (reproduce the search with --search-order).
  * T gates are drawn as the complex conjugate of the circuit (consistent with the
    paper's A = H_{X,-Y}^{⊗7} = T†XT and the target state T|+⟩):
    in the sampled circuit the injection is T† (stim placeholder S_DAG), the check
    opens with a T† layer and closes with a T layer, and the readout is T†·MPP(X̄)·T;
    in the figure T and T† are swapped throughout. The complex conjugate leaves the
    Pauli noise and every result distribution unchanged. --as-sampled produces the
    unswapped version (for checking against the sampled circuit).
  * Measurement boxes are coloured by segment: stabilizer round (blue), double check
    (orange), Z flag (purple). Full postselection: all 22 detectors participate in
    the postselection, and any trigger discards the run; below the figure a triangle
    is drawn at the step where a detector's last measurement completes (coloured by
    segment, no detector indices -- the D indices are dropped by design). The
    detector classification and the completion steps are still read from the stim
    file and checked by the program.

Usage (from the repository root):
    python verification/circuit_figures/gen_stage1_circuit.py             # writes out/stage1_circuit.tex next to the script
    python verification/circuit_figures/gen_stage1_circuit.py --report    # print the circuit facts only (qubit roles, gate counts, detector classes, reset/measure timing rules)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import stim

ROOT = Path(__file__).resolve().parents[2]
# The stage-1 formal batch data (manifest.json, cult_noiseless.stim,
# cult_input.clifft.txt) ships under data/stage1/ with the data batch; the
# pytest wrapper skips this figure until that directory exists.
RUN = ROOT / "data" / "stage1" / "unitary-T-zflag-compact-shots10000000000-formal-seed20261019"
STIM = RUN / "cult_noiseless.stim"
TTXT = RUN / "cult_input.clifft.txt"
OUT = Path(__file__).resolve().parent / "out" / "stage1_circuit.tex"

#: Row order (layout parameter, does not affect the circuit): the result of
#: `--search-order` (fewest total sub-columns, then shortest total CX vertical lines).
ROW_ORDER = None  # determined deterministically in main() by search_order(seed=SEARCH_SEED)
SEARCH_SEED = 20261020

# ---- layout (cm) ----
SUB = 0.40      # sub-column spacing within one step
GAP = 0.12      # extra whitespace between adjacent steps
ROW = 0.33      # row spacing
LABW = 0.55     # width of the left row labels
BOX = 0.27      # side length of a single-qubit gate box
TIER_GAP = 1.75  # vertical gap between the two tiers (incl. the lower tier's step numbers and segment labels)

SINGLE = ("R", "RX", "M", "MX", "S", "S_DAG")
RESET = ("R", "RX")
MEAS = ("M", "MX")


# ============================ reading the circuit ============================

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    man = json.loads((RUN / "manifest.json").read_text())
    for f in (STIM, TTXT):
        assert sha256(f) == man["circuits"][f.name], f"{f.name} sha256 mismatch against manifest"
    c = stim.Circuit.from_file(str(STIM))
    moments = [[]]          # moments[k] = [(gate, [targets...])]
    mpp = []                # final-segment MPP products (strings)
    for inst in c:
        if inst.name == "TICK":
            moments.append([])
            continue
        if inst.name in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"):
            continue
        if inst.name == "MPP":
            cur, comb = [], False
            for t in inst.targets_copy():
                if t.is_combiner:
                    comb = True
                    continue
                s = ("X" if t.is_x_target else "Y" if t.is_y_target else "Z") + str(t.value)
                if cur and not comb:
                    mpp.append(cur)
                    cur = []
                cur.append(s)
                comb = False
            mpp.append(cur)
            moments[-1].append(("MPP", None))
            continue
        moments[-1].append((inst.name, [t.value for t in inst.targets_copy()]))
    # only annotations remain after the last TICK
    assert moments[-1] == [], "after the last TICK only DETECTOR/OBSERVABLE annotations should remain"
    moments.pop()
    return man, c, moments, mpp


def records(moments, mpp):
    """Measurement-record index -> (step k, gate, qubit or product)."""
    recs = []
    for k, mo in enumerate(moments):
        for g, ts in mo:
            if g in MEAS:
                recs += [(k, g, q) for q in ts]
            elif g == "MPP":
                recs += [(k, "MPP", "*".join(p)) for p in mpp]
    return recs


def annotations(c, nrec):
    dets, obs = [], []
    for inst in c.flattened():
        if inst.name == "DETECTOR":
            dets.append((inst.gate_args_copy(), [nrec + t.value for t in inst.targets_copy()]))
        elif inst.name == "OBSERVABLE_INCLUDE":
            obs += [nrec + t.value for t in inst.targets_copy()]
    return dets, obs


def t_mode_check(moments):
    """Cross-check against the exact-T text: steps holding an S_DAG/S placeholder show
    T_DAG/T there, and the final segment's MPP over Y-basis qubits is rewritten as
    T_DAG · MPP over X-basis qubits · T. Returns the T-type gates of the sampled
    circuit."""
    tm = [[]]
    for line in TTXT.read_text().splitlines():
        if line == "TICK":
            tm.append([])
        elif line.split("(")[0].split(" ")[0] in ("T", "T_DAG", "MPP"):
            g, *ts = line.split()
            tm[-1].append((g, ts))
    assert len([m for m in tm if m is not None]) - 1 == len(moments)
    tgates = []
    for k, mo in enumerate(moments):
        want = [("T_DAG" if g == "S_DAG" else "T", [str(q) for q in ts]) for g, ts in mo if g in ("S", "S_DAG")]
        got = [x for x in tm[k] if x[0] != "MPP"]
        if k < len(moments) - 1:
            assert got == want, (k, got, want)
        tgates += [(k, g, [int(q) for q in ts]) for g, ts in got]
    last = tm[len(moments) - 1]
    assert [x[0] for x in last] == ["T_DAG", "MPP", "T", "MPP"], last
    return tgates, last


# ============================ facts ============================

def analyze(man, c, moments, mpp):
    nq = c.num_qubits
    body = moments[:-1]                       # body steps (excluding the final MPP boundary)
    assert [g for g, _ in moments[-1]] == ["MPP"]
    ops = {q: [] for q in range(nq)}          # q -> [(k, gate, role)]
    counts = {}
    for k, mo in enumerate(body):
        for g, ts in mo:
            if g == "CX":
                counts["CX"] = counts.get("CX", 0) + len(ts) // 2
                for i in range(0, len(ts), 2):
                    ops[ts[i]].append((k, g, "c"))
                    ops[ts[i + 1]].append((k, g, "t"))
            else:
                counts[g] = counts.get(g, 0) + len(ts)
                for q in ts:
                    ops[q].append((k, g, ""))
    for q in ops:
        ks = [k for k, _, _ in ops[q]]
        assert len(ks) == len(set(ks)), f"qubit {q} has more than one operation in the same step"
    data = sorted({int(s[1:]) for p in mpp for s in p})
    recs = records(moments, mpp)
    dets, obs = annotations(c, len(recs))
    # reset/measure timing rules
    viol = []
    intervals = {q: [] for q in range(nq)}
    for q, seq in ops.items():
        start = None
        for i, (k, g, _) in enumerate(seq):
            if g in RESET:
                if start is not None:
                    # re-reset without a measurement: the previous segment idles after
                    # its last use until this step (the wire is still drawn up to the
                    # reset; the noise model counts the idle time as prepared-but-unmeasured)
                    last = seq[i - 1][0]
                    viol.append(("re-reset-without-measure", q, k, f"last use step {last}, idle {k - last - 1}"))
                    intervals[q].append((start, k))
                start = k
                if i + 1 < len(seq) and seq[i + 1][0] != k + 1:
                    viol.append(("reset-wait", q, k, seq[i + 1][0]))
                if i + 1 == len(seq):
                    viol.append(("reset-unused", q, k, None))
            if g in MEAS:
                if i == 0 or seq[i - 1][0] != k - 1:
                    viol.append(("measure-wait", q, k, seq[i - 1][0] if i else None))
                intervals[q].append((start, k))
                start = None
        if start is not None:
            intervals[q].append((start, len(body)))     # alive until the final-segment MPP readout
        assert seq[0][1] in RESET, f"qubit {q} does not start with a reset"
    # idle steps between a data qubit's last operation and the MPP readout
    tail_wait = {q: len(body) - 1 - ops[q][-1][0] for q in data}
    # flags: only ever CX targets, reset and measured in the Z basis, once each
    flags = [q for q in range(nq)
             if all(r == "t" for _, g, r in ops[q] if g == "CX")
             and [g for _, g, _ in ops[q] if g not in ("CX",)] == ["R", "M"]]
    flag_partners = {f: [ctl for k in range(len(body)) for g, ts in body[k] if g == "CX"
                         for ctl, tg in zip(ts[::2], ts[1::2]) if tg == f] for f in flags}
    # segments: the check starts at the single-qubit-gate layer on the 7 data qubits;
    # the stabilizer round starts at the most recent reset of the qubits measured by
    # the last batch of measurements before the check
    tlayer = [k for k, mo in enumerate(body) for g, ts in mo if g in ("S", "S_DAG") and sorted(ts) == data]
    check0 = tlayer[0]
    inj_t = [(k, ts) for k, mo in enumerate(body) for g, ts in mo if g in ("S", "S_DAG") and len(ts) == 1]
    assert len(inj_t) == 1
    meas_before = [k for k in range(check0) if any(g in MEAS for g, _ in body[k])]
    rnd_end = meas_before[-1]
    rnd_q = [q for g, ts in body[rnd_end] if g in MEAS for q in ts]
    rnd0 = min(max(k for k, g, _ in ops[q] if g in RESET and k < rnd_end) for q in rnd_q)
    seg = {"injection": (0, rnd0 - 1), "round": (rnd0, rnd_end), "check": (check0, len(body) - 1),
           "readout": (len(body), len(body))}
    assert rnd_end == check0 - 1, "the stabilizer round and the check must be adjacent"
    # detector classification
    def cls_of_rec(r):
        k, g, q = recs[r]
        if g == "MPP":
            return "readout"
        if q in flags:
            return "flag"
        return "check" if k >= check0 else "round"
    det_info = []
    for i, (coord, rs) in enumerate(dets):
        cl = {cls_of_rec(r) for r in rs}
        if "readout" in cl:
            kind = "readout"
        elif "flag" in cl:
            kind = "flag"
        elif "check" in cl:
            kind = "check"
        else:
            kind = "round"
        det_info.append({"id": i, "coord": coord, "recs": [recs[r] for r in rs], "kind": kind,
                         "complete": max(recs[r][0] for r in rs), "tagged_-9": len(coord) == 5 and coord[4] == -9})
    used = sorted({r for _, rs in dets for r in rs})
    tgates, tlast = t_mode_check(moments)
    roles = {}
    for q in range(nq):
        if q in flags:
            roles[q] = "flag"
        elif q in data:
            roles[q] = "data"
        else:
            roles[q] = "ancilla"
    return dict(nq=nq, body=body, ops=ops, counts=counts, data=data, recs=recs, dets=det_info, obs=obs,
                used=used, viol=viol, intervals=intervals, tail_wait=tail_wait, flags=flags,
                flag_partners=flag_partners, seg=seg, inj_t=inj_t, tlayer=tlayer, tgates=tgates, tlast=tlast,
                roles=roles, mpp=mpp)


def report(F, man):
    p = print
    p(f"circuit sha256 {man['circuits']['cult_noiseless.stim']}")
    p(f"qubits {F['nq']}; body steps {len(F['body'])} (TICK segments {len(F['body']) + 1}, final segment = MPP readout)")
    p(f"data (final-segment MPP support) {F['data']}; flags {F['flags']} (CX sources {F['flag_partners']}); "
      f"ancillas {[q for q, r in F['roles'].items() if r == 'ancilla']}")
    p(f"gate counts (body) {F['counts']}; final-segment MPP products {len(F['mpp'])}: {['*'.join(x) for x in F['mpp']]}")
    p(f"segments (0-based step indices) {F['seg']}; injection single-qubit gate {F['inj_t']}; data-layer single-qubit-gate steps {F['tlayer']}")
    p(f"T-type gates in the exact-T text {F['tgates']}; final segment {F['tlast']}")
    p("live intervals per qubit (reset step, measure step; measure step = 41 means alive until the MPP readout):")
    for q in range(F["nq"]):
        p(f"  q{q:<2} {F['roles'][q]:<7} {F['intervals'][q]}  ops={[(k, g) for k, g, _ in F['ops'][q]]}")
    p(f"timing-rule violations {F['viol'] or 'none'}; idle steps from each data qubit's last operation to the readout {F['tail_wait']}")
    p(f"measurement records {len(F['recs'])}; records entering detectors {len(F['used'])}; records entering only the observable "
      f"{[F['recs'][r] for r in set(F['obs']) - set(F['used'])]}; observable {[F['recs'][r] for r in F['obs']]}")
    from collections import Counter
    p(f"detector classes {dict(Counter(d['kind'] for d in F['dets']))}; tagged (-1,-9) {sum(d['tagged_-9'] for d in F['dets'])}")
    for d in F["dets"]:
        p(f"  D{d['id']:<2} {d['kind']:<7} completes at step {d['complete']}  coord={d['coord']}  recs={d['recs']}")


# ============================ layout ============================

def items_of(mo, pos):
    out = []
    for g, ts in mo:
        if g == "CX":
            out += [(ts[i], ts[i + 1]) for i in range(0, len(ts), 2)]
        elif g in SINGLE:
            out += [(q, q) for q in ts]
    return out


def subcols(mo, pos):
    """Split the gates of one step into sub-columns: greedy interval-graph colouring
    (the rows spanned by a CX vertical line must not intersect the other gates of the
    same column). Returns [(sub-column index, gate)]."""
    iv = sorted(((min(pos[a], pos[b]), max(pos[a], pos[b])), (a, b)) for a, b in items_of(mo, pos))
    ends, out = [], []
    for (lo, hi), it in iv:
        for j, e in enumerate(ends):
            if e < lo:
                ends[j] = hi
                out.append((j, it))
                break
        else:
            ends.append(hi)
            out.append((len(ends) - 1, it))
    return out, max(1, len(ends))


def order_cost(order, body):
    pos = {q: i for i, q in enumerate(order)}
    tot = sum(subcols(mo, pos)[1] for mo in body)
    span = sum(abs(pos[a] - pos[b]) for mo in body for a, b in items_of(mo, pos))
    return tot, span


def search_order(body, nq, seed=SEARCH_SEED, restarts=40, iters=2500):
    rng = random.Random(seed)
    best = None
    for _ in range(restarts):
        cur = list(range(nq))
        rng.shuffle(cur)
        cc = order_cost(cur, body)
        for _ in range(iters):
            i, j = rng.sample(range(nq), 2)
            n = cur[:]
            n[i], n[j] = n[j], n[i]
            nc = order_cost(n, body)
            if nc <= cc:
                cur, cc = n, nc
        if best is None or cc < best[0]:
            best = (cc, cur)
    return best[1], best[0]


def f(v):
    return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) > 1e-9 else "0"


def build_tikz(F, order, mirror=True):
    body, nq = F["body"], F["nq"]
    seg = F["seg"]
    pos = {q: i for i, q in enumerate(order)}
    nb = len(body)
    tiers = [(0, seg["round"][1]), (seg["check"][0], nb)]          # closed intervals (nb = readout segment)
    flags = set(F["flags"])
    inj_k = F["inj_t"][0][0]
    meas_cls = {}
    for k, mo in enumerate(body):
        for g, ts in mo:
            if g in MEAS:
                for q in ts:
                    meas_cls[(k, q)] = "flag" if q in flags else ("chk" if k >= seg["check"][0] else "rnd")
    # single-qubit gate labels (complex-conjugate drawing: T <-> T-dagger swapped)
    def tlabel(g):
        sampled_dag = (g == "S_DAG")            # sampled circuit: S_DAG -> T-dagger, S -> T
        dag = (not sampled_dag) if mirror else sampled_dag
        return r"$T^{\dagger}$" if dag else r"$T$"

    out = []
    w = out.append
    y_top = 0.0
    det_by_k = {}
    for d in F["dets"]:
        det_by_k.setdefault(d["complete"], []).append(d["id"])

    for ti, (k0, k1) in enumerate(tiers):
        ks = list(range(k0, k1 + 1))
        alive_rows = [q for q in order if any(a <= k1 and b >= k0 for a, b in F["intervals"][q])]
        ry = {q: y_top - i * ROW for i, q in enumerate(alive_rows)}
        y_bot = ry[alive_rows[-1]]
        # column coordinates
        xs, colw = {}, {}
        x = LABW
        for k in ks:
            if k == nb:
                n = 1
                place = None
            else:
                place, n = subcols(body[k], pos)
            colw[k] = (x, n, place)
            x += n * SUB + GAP
        x_end = x - GAP
        def cx_of(k, j):
            return colw[k][0] + (j + 0.5) * SUB
        def kc(k):
            return colw[k][0] + colw[k][1] * SUB / 2
        # background bands (one per step, alternating shades)
        for k in ks:
            x0 = colw[k][0] - GAP / 2
            x1 = colw[k][0] + colw[k][1] * SUB + GAP / 2
            sty = "bandA" if k % 2 == 0 else "bandB"
            if k == nb:
                continue
            w(rf"\fill[{sty}] ({f(x0)},{f(y_top + ROW * 0.55)}) rectangle ({f(x1)},{f(y_bot - ROW * 0.55)});")
        # step numbers
        for k in ks:
            if k < nb:
                w(rf"\node[stepnum] at ({f(kc(k))},{f(y_top + ROW * 0.95)}) {{{k + 1}}};")
        # segment labels (bracket line + name)
        names = {"injection": "injection", "round": "stabilizer round",
                 "check": r"double check with $Z$ flags", "readout": "readout"}
        for s, (a, b) in seg.items():
            if a < k0 or b > k1 or s == "readout":
                continue
            xa, xb = colw[a][0] - GAP / 2 + 0.03, colw[b][0] + colw[b][1] * SUB + GAP / 2 - 0.03
            yb = y_top + ROW * 1.75
            w(rf"\draw[segline] ({f(xa)},{f(yb - 0.07)}) -- ({f(xa)},{f(yb)}) -- ({f(xb)},{f(yb)}) -- ({f(xb)},{f(yb - 0.07)});")
            w(rf"\node[seglab] at ({f((xa + xb) / 2)},{f(yb)}) {{{names[s]}}};")
        # row labels
        for q in alive_rows:
            sty = {"data": "rlabD", "ancilla": "rlabA", "flag": "rlabF"}[F["roles"][q]]
            w(rf"\node[{sty}] at ({f(LABW - 0.08)},{f(ry[q])}) {{{q + 1}}};")  # row numbers 1-based, stim indices + 1
        # wires (live intervals intersected with this tier)
        for q in alive_rows:
            for a, b in F["intervals"][q]:
                if b < k0 or a > k1:
                    continue
                xa = (cx_of(a, [j for j, it in colw[a][2] if it == (q, q)][0]) if a >= k0
                      else LABW)
                if b > k1:
                    xb = x_end
                elif b == nb:
                    xb = kc(nb)
                else:
                    xb = cx_of(b, [j for j, it in colw[b][2] if it == (q, q)][0])
                sty = "wireF" if F["roles"][q] == "flag" else "wire"
                w(rf"\draw[{sty}] ({f(xa)},{f(ry[q])}) -- ({f(xb)},{f(ry[q])});")
        # gates
        for k in ks:
            if k == nb:
                continue
            gate_of = {}
            for g, ts in body[k]:
                if g in SINGLE:
                    for q in ts:
                        gate_of[q] = g
            for j, (a, b) in colw[k][2]:
                xq = cx_of(k, j)
                if a != b:          # CX a->b
                    fl = b in flags
                    lst = "cxF" if fl else "cx"
                    w(rf"\draw[{lst}] ({f(xq)},{f(ry[a])}) -- ({f(xq)},{f(ry[b])});")
                    w(rf"\fill[{'ctlF' if fl else 'ctl'}] ({f(xq)},{f(ry[a])}) circle (0.045);")
                    w(rf"\node[{'tgtF' if fl else 'tgt'}] at ({f(xq)},{f(ry[b])}) {{}};")
                    continue
                q, g = a, gate_of[a]
                if g == "R":
                    w(rf"\node[rbox] at ({f(xq)},{f(ry[q])}) {{$0$}};")
                elif g == "RX":
                    w(rf"\node[rbox] at ({f(xq)},{f(ry[q])}) {{$+$}};")
                elif g in MEAS:
                    sty = {"rnd": "mR", "chk": "mC", "flag": "mF"}[meas_cls[(k, q)]]
                    w(rf"\node[{sty}] at ({f(xq)},{f(ry[q])}) {{${'Z' if g == 'M' else 'X'}$}};")
                else:
                    sty = "injbox" if k == inj_k else "tbox"
                    w(rf"\node[{sty}] at ({f(xq)},{f(ry[q])}) {{{tlabel(g)}}};")
        # readout boundary
        if k1 == nb:
            dq = [q for q in alive_rows if F["roles"][q] == "data"]
            yt, yb_ = max(ry[q] for q in dq), min(ry[q] for q in dq)
            xm = kc(nb)
            w(rf"\node[mppbox,minimum height={f(yt - yb_ + 0.30)}cm] at ({f(xm)},{f((yt + yb_) / 2)}) "
              rf"{{\rotatebox{{90}}{{noise-free readout}}}};")
        # detector completion marks (full postselection: any trigger discards the run);
        # triangles only, no indices
        for k in ks:
            ids = det_by_k.get(k)
            if not ids:
                continue
            kinds = {F["dets"][i]["kind"] for i in ids}
            col = {"round": "mqDark", "check": "dcCol", "flag": "dsCol", "readout": "edgeGray"}[kinds.pop()]
            assert not kinds
            xm = kc(k)
            yt = y_bot - ROW * 0.62
            w(rf"\fill[{col}] ({f(xm)},{f(yt)}) -- ++(-0.06,-0.1) -- ++(0.12,0) -- cycle;")
        if ti == 0:
            t0_end = x_end
        tier_top = y_top
        y_top = y_bot - TIER_GAP
    legend_x = x_end + 0.9
    return "\n".join(out), legend_x, tier_top + 0.1, t0_end


PREAMBLE = r"""%% Stage-1 circuit (standalone TikZ) -- appendix figure Fig. 9 (App. E.4).
%% GENERATED by verification/circuit_figures/gen_stage1_circuit.py -- do not edit by hand.
%% Source: data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019/
%%   cult_noiseless.stim (sha256 %(sha)s; %(nq)d qubits, %(nb)d body steps, %(nd)d detectors),
%%   T gates checked against cult_input.clifft.txt (the sampled exact-T text).
%% T labels %(tnote)s
%% Steps = stim TICK moments (step k = moment k-1); gates of one step that would overlap are split into
%%   sub-columns on one shaded band.  Wires drawn only between reset and measurement.
%% Measurement colour = segment (blue: stabilizer round; orange: double check; purple: Z flag).
%% Triangles (no detector indices): placed at the steps where detectors' last measurements occur;
%%   all %(nd)d detectors are postselected (full mask).  Palette as in Fig. 1 of the paper.
\documentclass[tikz,border=4pt]{standalone}
\usepackage{amsmath,amssymb,graphicx}
\usetikzlibrary{arrows.meta}
\providecommand{\ket}[1]{\left|#1\right\rangle}

\definecolor{mqDark}{RGB}{43,123,232}
\definecolor{mqLight}{RGB}{214,233,254}
\definecolor{tqDark}{RGB}{0,166,147}
\definecolor{tqLight}{RGB}{206,244,237}
\definecolor{dcCol}{RGB}{240,150,40}
\definecolor{dsCol}{RGB}{140,60,170}
\definecolor{edgeGray}{RGB}{95,95,95}
\definecolor{noteGray}{RGB}{70,70,70}
\definecolor{cellEdge}{RGB}{40,40,40}

\begin{document}
\begin{tikzpicture}[
  font=\scriptsize,
  bandA/.style={fill=black!5},
  bandB/.style={fill=black!2},
  stepnum/.style={font=\fontsize{5.5}{6}\selectfont,text=noteGray,inner sep=0pt},
  segline/.style={draw=edgeGray,line width=0.4pt},
  seglab/.style={font=\scriptsize,text=cellEdge,fill=white,inner sep=1.2pt},
  rlabD/.style={anchor=east,font=\scriptsize\bfseries,text=cellEdge,inner sep=0.5pt},
  rlabA/.style={anchor=east,font=\scriptsize,text=edgeGray,inner sep=0.5pt},
  rlabF/.style={anchor=east,font=\scriptsize\bfseries,text=dsCol,inner sep=0.5pt},
  wire/.style={draw=cellEdge,line width=0.45pt},
  wireF/.style={draw=dsCol,line width=0.45pt},
  cx/.style={draw=cellEdge,line width=0.5pt},
  cxF/.style={draw=dsCol,line width=0.5pt},
  ctl/.style={fill=cellEdge},
  ctlF/.style={fill=dsCol},
  tgt/.style={circle,draw=cellEdge,fill=white,line width=0.5pt,inner sep=0pt,minimum size=0.19cm,
    path picture={\draw[cellEdge,line width=0.5pt] (path picture bounding box.north) -- (path picture bounding box.south)
      (path picture bounding box.west) -- (path picture bounding box.east);}},
  tgtF/.style={tgt,draw=dsCol,path picture={\draw[dsCol,line width=0.5pt] (path picture bounding box.north) --
      (path picture bounding box.south) (path picture bounding box.west) -- (path picture bounding box.east);}},
  gbase/.style={draw=cellEdge,line width=0.45pt,inner sep=0pt,minimum width=%(box)scm,minimum height=%(box)scm,
    text height=1.5mm,text depth=0.1mm,font=\scriptsize},
  rbox/.style={gbase,fill=white},
  tbox/.style={gbase,fill=white,font=\fontsize{6}{6}\selectfont},
  injbox/.style={gbase,fill=tqLight,draw=tqDark,line width=0.7pt,font=\fontsize{6}{6}\selectfont},
  mR/.style={gbase,fill=mqLight,draw=mqDark,line width=0.6pt},
  mC/.style={gbase,fill=dcCol!22,draw=dcCol!85!black,line width=0.6pt},
  mF/.style={gbase,fill=dsCol!15,draw=dsCol,line width=0.6pt},
  mppbox/.style={draw=cellEdge,fill=black!8,line width=0.5pt,rounded corners=1pt,minimum width=0.34cm,inner sep=0pt,
    font=\fontsize{5.5}{6}\selectfont},
  ann/.style={font=\scriptsize,text=noteGray,inner sep=1pt,anchor=west},
]
"""

LEGEND = r"""
%% ---- legend (beside the lower row) ----
\begin{scope}[shift={(%(lx)s,%(ly)s)}]
\node[rbox] at (0,0) {$0$}; \node[rbox] at (0.34,0) {$+$};
\node[ann] at (0.55,0) {reset to $\ket{0}$ / $\ket{+}$};
\node[mR] at (0,-0.42) {$Z$}; \node[mR] at (0.34,-0.42) {$X$};
\node[ann] at (0.55,-0.42) {measurement, stabilizer round};
\node[mC] at (0,-0.84) {$X$};
\node[ann] at (0.55,-0.84) {measurement, double check};
\node[mF] at (0,-1.26) {$Z$};
\node[ann] at (0.55,-1.26) {measurement, $Z$ flag};
\node[injbox] at (0,-1.68) {%(inj)s}; \node[tbox] at (0.34,-1.68) {$T$};
\node[ann] at (0.55,-1.68) {injected %(inj)s / transversal $T$, $T^{\dagger}$ layers};
\draw[cx] (0,-2.0) -- (0,-2.3); \fill[ctl] (0,-2.0) circle (0.045); \node[tgt] at (0,-2.3) {};
\draw[cxF] (0.34,-2.0) -- (0.34,-2.3); \fill[ctlF] (0.34,-2.0) circle (0.045); \node[tgtF] at (0.34,-2.3) {};
\node[ann] at (0.55,-2.15) {CX; CX onto a $Z$ flag};
\fill[edgeGray] (0.17,-2.66) -- ++(-0.06,-0.1) -- ++(0.12,0) -- cycle;
\node[ann] at (0.55,-2.68) {postselection checks completed here};
\node[ann] at (0.55,-2.98) {all %(nd)d detectors are postselected};
\node[ann] at (0.55,-3.4) {rows: \textbf{data}, \textcolor{edgeGray}{ancilla}, \textcolor{dsCol}{\textbf{flag}} qubit};
\end{scope}
\end{tikzpicture}
\end{document}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="print the circuit facts only")
    ap.add_argument("--search-order", action="store_true", help="print the row-order search result")
    ap.add_argument("--as-sampled", action="store_true", help="no complex conjugate (T labels as sampled), for checking only")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    man, c, moments, mpp = load()
    F = analyze(man, c, moments, mpp)
    assert F["nq"] == man["circuit_info"]["num_qubits"] and len(F["dets"]) == man["circuit_info"]["num_detectors"]
    assert len(F["body"]) == man["circuit_info"]["body_steps"]
    if a.report:
        report(F, man)
        return
    order, cost = search_order(F["body"], F["nq"])
    if a.search_order:
        print("row order", order, "(subcolumns, CX span) =", cost, "; index order:", order_cost(list(range(F["nq"])), F["body"]))
        return
    mirror = not a.as_sampled
    body_tex, lx, ly, _ = build_tikz(F, order, mirror=mirror)
    tnote = ("drawn as the complex conjugate of the sampled circuit (T <-> T-dagger): "
             "sampled injection T-dagger, check layers T-dagger ... T, readout T-dagger.MPP(X-bar).T"
             if mirror else "as sampled (unswapped T and T-dagger; for checking)")
    head = PREAMBLE % dict(sha=man["circuits"]["cult_noiseless.stim"], nq=F["nq"], nb=len(F["body"]),
                           nd=len(F["dets"]), box=f(BOX), tnote=tnote)
    inj = r"$T$" if mirror else r"$T^{\dagger}$"
    leg = LEGEND % dict(lx=f(lx), ly=f(ly), inj=inj, nd=len(F["dets"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(head + body_tex + "\n" + leg)
    print("wrote", a.out, "row order", order, "cost", cost)


if __name__ == "__main__":
    main()
