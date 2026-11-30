"""Trace all weight-3 logical-failure combinations of the route-2 (l=5, stim S surrogate, p=1e-3, p_init=0)
exact E3 enumeration to their circuit locations and mechanisms.

Usage (from this directory):
  python trace_w3.py --schedule sync|pipe [--rounds7 1] [--check single] [--l 5] [--out out]
Output: <out>/trace_<schedule>[_b<rounds7>][_<check>].json (refuses to overwrite an existing file).

Method:
1. build_route2(version="stim", p_init=0, rounds13=2, tree="ring", latency=0, schedule=...); the DEM is not
   decomposed; switching.checks.distance.signatures merges it into (detector set, obs set) signatures (the
   same conventions as switching.checks.route2_verify.e3_one).
2. The triple enumeration = the same hash prescreen + exact dictionary confirmation as
   route2_verify.enumerate_low (this file only records the index triples; the logic is copied line for line).
   The result is reconciled against exact_low_weight's n3.
3. Each signature is mapped back to all of its circuit locations (tick, step name, gate, targets, Paulis)
   with circuit.explain_detector_error_model_errors(dem_filter=..., reduce_to_one_representative_error=False).
4. For each triple, the first circuit location of each signature is injected one by one on the noiseless
   circuit with stim.FlipSimulator (randomization disabled), checking: no detector fires, and the obs flips
   agree with the DEM; the net Pauli on the data at the end of the BC7 CX layers (before bc7:meas) and the
   BC7 measurement flips are recorded.
5. analyze_w3.py then classifies the triples after normalization by the BC translation symmetry
   (i,j) -> (i+a, j+b) (both halves shifted together).
"""
from __future__ import annotations

import argparse
import json
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import stim

HERE = Path(__file__).resolve().parent          # verification/circuit_level/w3_hooks
ROOT = HERE.parents[2]                          # the repository root
sys.path.insert(0, str(ROOT))

from switching.checks.distance import exact_low_weight, signatures  # noqa: E402
from switching.checks.route2_verify import _hashes  # noqa: E402
from switching.core.codes import BCCode, M7, embedding  # noqa: E402
from switching.core.detectors import anchor_basis  # noqa: E402
from switching.routes.route2 import build_route2  # noqa: E402

NOISE = {"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "E",
         "ELSE_CORRELATED_ERROR", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}


def peak_mb():
    return (round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
            if resource else None)


def triples(P):
    """The same enumeration as route2_verify.enumerate_low (line-for-line identical logic); returns the keys
    and the list of (i, j, k) index triples."""
    keys = [k for k in P if k[0] != 0]
    d = [k[0] for k in keys]
    lg = [k[1] for k in keys]
    ndet = max(x.bit_length() for x in d)
    H = _hashes(d, ndet)
    bydet: dict = {}
    for i, x in enumerate(d):
        bydet.setdefault(x, []).append(i)
    Hs = np.unique(H)
    out = []
    n = len(d)
    for i in range(n - 2):
        x = H[i + 1:] ^ H[i]
        pos = np.searchsorted(Hs, x)
        pos[pos >= len(Hs)] = len(Hs) - 1
        for jj in np.nonzero(Hs[pos] == x)[0].tolist():
            j = i + 1 + jj
            for k in bydet.get(d[i] ^ d[j], ()):
                if k > j and lg[i] ^ lg[j] ^ lg[k]:
                    out.append((i, j, k))
    return keys, out


class Roles:
    def __init__(self, l, sw):
        self.l = l
        c7, c13 = BCCode(l, M7), BCCode(l, 13)
        self.c7 = c7
        self.n13, self.k13, self.k7 = c13.n, c13.nchk, c7.nchk
        cols, bell = embedding(l)
        self.inv7 = {int(p): q for q, p in enumerate(cols)}
        self.bell = {q for pr in bell for q in pr}
        self.pbase = self.n13 + 2 * self.k13
        self.acc = set(sw.params.get("accumulators", []))

    def coord7(self, q):
        b, r = divmod(q, self.l * M7)
        i, j = divmod(r, M7)
        return (b, i, j)

    def role(self, phys):
        if phys < self.n13:
            if phys in self.inv7:
                return ("d", self.coord7(self.inv7[phys]))
            return ("bell", phys)
        if phys < self.n13 + self.k13:
            c = phys - self.n13
            return ("xa", divmod(c, M7)) if c < self.k7 else ("xa13", c)
        if phys < self.pbase:
            c = phys - self.n13 - self.k13
            return ("za", divmod(c, M7)) if c < self.k7 else ("za13", c)
        if phys in self.acc:
            return ("acc", phys)
        return ("partner", phys)


def loc_desc(loc, labels, roles):
    t = loc.tick_offset
    lab = "input" if t == 0 else (labels[t - 1] if t - 1 < len(labels) else "final")
    gate = loc.instruction_targets.gate
    tgts = [x.gate_target.value for x in loc.instruction_targets.targets_in_range if x.gate_target.is_qubit_target]
    paulis = []
    for x in loc.flipped_pauli_product:
        g = x.gate_target
        P = "Y" if g.is_y_target else ("X" if g.is_x_target else "Z")
        paulis.append((g.value, P))
    pm = dict(paulis)
    return dict(tick=t, step=lab, gate=gate, noise=loc.instruction_targets.gate, targets=tgts,
                target_roles=[roles.role(q) for q in tgts],
                pauli=[(q, pm.get(q, "I")) for q in tgts],
                instr=loc.stack_frames[0].instruction_offset)


def sig_to_dem_line(det, obs, ndet):
    s = "error(0.001)"
    b = 0
    while det:
        if det & 1:
            s += f" D{b}"
        det >>= 1
        b += 1
    b = 0
    while obs:
        if obs & 1:
            s += f" L{b}"
        obs >>= 1
        b += 1
    return s


def flip_inject(circ, injections, snap_ticks, nq, snap_after=None):
    """Noiseless circuit + Pauli injection at chosen instruction offsets. injections: {instr_offset: [(q, P), ...]}
    (applied at that noise instruction). Returns (detector flips, obs flips, measurement flips, {tick: frame
    PauliString})."""
    sim = stim.FlipSimulator(batch_size=1, disable_stabilizer_randomization=True, num_qubits=nq)
    tick = 0
    snaps = {}
    for idx, ins in enumerate(circ):
        if isinstance(ins, stim.CircuitRepeatBlock):
            raise RuntimeError("unexpected REPEAT")
        name = ins.name
        if name == "TICK":
            tick += 1
            if tick in snap_ticks:
                snaps[tick] = sim.peek_pauli_flips(instance_index=0)
            continue
        if name in NOISE:
            for q, P in injections.get(idx, ()):
                mask = np.zeros((nq, 1), dtype=np.bool_)
                mask[q, 0] = True
                sim.broadcast_pauli_errors(pauli=P, mask=mask)
            continue
        sim.do(ins)
        if idx == snap_after:
            snaps["after_ff"] = sim.peek_pauli_flips(instance_index=0)
    det = np.nonzero(sim.get_detector_flips()[:, 0])[0].tolist()
    obs = np.nonzero(sim.get_observable_flips()[:, 0])[0].tolist()
    meas = np.nonzero(sim.get_measurement_flips()[:, 0])[0].tolist()
    return det, obs, meas, snaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", default="pipe")
    ap.add_argument("--rounds7", type=int, default=1)
    ap.add_argument("--check", default="single")
    ap.add_argument("--l", type=int, default=5)
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    t0 = time.time()
    sw = build_route2(p=1e-3, p_init=0.0, l=a.l, rounds13=2, tree="ring", latency_steps=0, version="stim",
                      schedule=a.schedule, rounds7=a.rounds7, check=a.check)
    circ = sw.circuit.flattened()
    labels = sw.params["step_labels"]
    roles = Roles(a.l, sw)
    dem = circ.detector_error_model(decompose_errors=False)
    ndet = dem.num_detectors
    P = signatures(dem)
    ex = exact_low_weight(P)
    keys, T = triples(P)
    assert len(T) == ex["n3"], (len(T), ex["n3"])
    print(f"n_sig={ex['n_sig']} wt1={ex['wt1']} wt2={ex['wt2']} n3={ex['n3']} P3={ex['P3']:.4g} "
          f"t={time.time()-t0:.0f}s", flush=True)
    res = dict(l=a.l, schedule=a.schedule, rounds7=a.rounds7, check=a.check, tree="ring", latency_steps=0,
               rounds13=2, p=1e-3, p_init=0.0, version="stim", n_sig=ex["n_sig"], wt1=ex["wt1"], wt2=ex["wt2"],
               n3=ex["n3"], P3=ex["P3"], num_detectors=ndet, num_steps=len(labels))
    if not T:
        res["peak_MB"] = peak_mb()
        res["t_s"] = round(time.time() - t0, 1)
        return res, a
    used = sorted({x for t in T for x in t})
    filt = stim.DetectorErrorModel("\n".join(sig_to_dem_line(*keys[u], ndet) for u in used))
    expl = circ.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=False)
    locs = {}
    for e in expl:
        det = obs = 0
        for tt in e.dem_error_terms:
            t = tt.dem_target
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        locs[(det, obs)] = [loc_desc(L, labels, roles) for L in e.circuit_error_locations]
    # detector coordinates
    dcoord = circ.get_detector_coordinates()
    first_meas_tick = 1 + next(i for i, s in enumerate(labels) if s.endswith(":meas") and s.startswith("bc7"))
    # tick number = step number + 1; the snapshot at the TICK of the bc7:meas step = end of the CX layers
    snap_meas = first_meas_tick           # entering the bc7:meas step (that step's TICK)
    first_chk = 1 + next(i for i, s in enumerate(labels) if s.startswith("check"))
    # feedforward = the first batch of classically controlled CX/CZ (rec targets) after the BC7 measurement;
    # take the frame after its last instruction
    ff_idx = [i for i, ins in enumerate(circ) if ins.name in ("CX", "CZ")
              and any(t.is_measurement_record_target for t in ins.targets_copy())]
    ff_last = None
    if ff_idx:                                   # the first contiguous run of controlled gates
        ff_last = ff_idx[0]
        for x in ff_idx[1:]:
            if x != ff_last + 1:
                break
            ff_last = x
    nq = circ.num_qubits
    # measurement index -> role (one BC7 round of measurements)
    sig_info = {}
    for u in used:
        k = keys[u]
        L = locs[k]
        sig_info[u] = dict(dets=[b for b in range(ndet) if (k[0] >> b) & 1], obs=[b for b in range(16) if (k[1] >> b) & 1],
                           p=P[k], n_locs=len(L), locs=L)
    # identify the BC7 measurement indices: inject nothing; one error-free pass gives the measurement count,
    # then take the measurement targets from the instructions of the bc7:meas step
    meas_role = {}
    mcount = 0
    tick = 0
    for ins in circ:
        if ins.name == "TICK":
            tick += 1
            continue
        if ins.name in ("M", "MX", "MR", "MRX", "MY"):
            for tg in ins.targets_copy():
                if tick == snap_meas:
                    meas_role[mcount] = (ins.name, roles.role(tg.value))
                mcount += 1
        elif ins.name == "MPP":
            mcount += sum(1 for tg in ins.targets_copy() if not tg.is_combiner)
    D1 = anchor_basis(roles.c7.H, roles.c7.steane_stabilizer_vectors())
    anchored = set(np.nonzero(D1.any(0))[0].tolist())     # checks that entered an anchor (appear in a row combination)
    rows = []
    for (i, j, k) in T:
        inj = defaultdict(list)
        faults = []
        for u in (i, j, k):
            L0 = sig_info[u]["locs"][0]
            for q, Pp in L0["pauli"]:
                if Pp != "I":
                    inj[L0["instr"]].append((q, Pp))
            faults.append(u)
        det, obs, meas, snaps = flip_inject(circ, inj, {snap_meas}, nq, ff_last)
        # run the faults separately, record each one's own BC7 measurement flips and data frame at the end of
        # the CX layers
        per = []
        for u in (i, j, k):
            L0 = sig_info[u]["locs"][0]
            inj1 = {L0["instr"]: [(q, Pp) for q, Pp in L0["pauli"] if Pp != "I"]}
            d1, o1, m1, s1 = flip_inject(circ, inj1, {snap_meas}, nq, ff_last)
            per.append(dict(sig=u, dets=d1, det_coords=[list(dcoord[x]) for x in d1], obs=o1,
                            bc7_meas_flips=[meas_role[m] for m in m1 if m in meas_role],
                            data_after_cx=_data_frame(s1.get(snap_meas), roles),
                            data_at_check=_data_frame(s1.get("after_ff"), roles)))
        rows.append(dict(sigs=[i, j, k], P=float(P[keys[i]] * P[keys[j]] * P[keys[k]]), sim_dets=det, sim_obs=obs,
                         dem_obs=[b for b in range(16) if ((keys[i][1] ^ keys[j][1] ^ keys[k][1]) >> b) & 1],
                         bc7_meas_flips=[meas_role[m] for m in meas if m in meas_role],
                         data_after_cx=_data_frame(snaps.get(snap_meas), roles),
                         data_at_check=_data_frame(snaps.get("after_ff"), roles), per_fault=per))
    res.update(sigs={str(u): sig_info[u] for u in used}, triples=rows, anchored_checks=sorted(anchored),
               snap_ticks=dict(after_bc7_cx=snap_meas, ff_last_instr=ff_last),
               ff_pivots=None)
    res["all_sim_undetected"] = all(not r["sim_dets"] for r in rows)
    res["all_sim_obs_match"] = all(r["sim_obs"] == r["dem_obs"] for r in rows)
    res["peak_MB"] = peak_mb()
    res["t_s"] = round(time.time() - t0, 1)
    return res, a


def _data_frame(ps, roles):
    if ps is None:
        return None
    out = []
    for q in range(len(ps)):
        v = ps[q]
        if v:
            r = roles.role(q)
            out.append([r[0], list(r[1]) if isinstance(r[1], tuple) else r[1], "_XYZ"[v]])
    return out


if __name__ == "__main__":
    res, a = main()
    name = f"trace_{a.schedule}" + (f"_b{a.rounds7}" if a.rounds7 != 1 else "") + (f"_{a.check}" if a.check != "single" else "")
    outdir = Path(a.out)
    dst = outdir / f"{name}.json"
    if dst.exists():
        print(f"{dst} already exists, refusing to overwrite"); sys.exit(2)
    outdir.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print("wrote", name, "peak_MB", res["peak_MB"], "t", res["t_s"], flush=True)
