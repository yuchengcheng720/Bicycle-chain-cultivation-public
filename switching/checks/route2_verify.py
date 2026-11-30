"""Route 2 verification: B (feedforward weights and measurement errors detectable), E1 (p=0
determinism and negative controls), E2 (idle census), E3 (exact enumeration), E4 (check
miss-factor c-prime), E5 (clifft true-T feasibility and live runs), E6 (S-surrogate per-layer
retention).

CLI (from the switching/ directory): python checks/route2_verify.py <ff|e1|e2|e3|e4|e5|e5_hook|e6> [--out DIR] [options]
Each task writes DIR/<task>.json (default switching/results/route2_verify/; an existing json
of the same name is refused -- exit code 2; use --tag or --out).

E3 conventions (as checks/distance.py): p_init = 0, DEM not decomposed, exact (detector set,
observable set) signature merging; all detectors treated as postselected.
  n3 / P4 classified by "number of nontrivial rings": the stim variant (Ybar13 readout, residual
  Xbar/Zbar visible, Ybar invisible) counts rings = the number of flipped observables; the
  stim_ref variant is always built on the relative frame (build_route2(...,
  _ref_frame="rel"); the default absolute frame only supports catm3z/pipe, while this script's
  sync/jit variants and the ring_count decoding use the relative-frame convention):
  (reference qubits, residual Xbar/Ybar/Zbar all visible, modulo prod_r Ybar_r -- the check has
  projected it onto a stabilizer) per ring (A_r, B_r XOR B_0) decides nontriviality; the smaller of
  the two B_0 choices gives the ring count (choosing B_0 = 1 means a prod-Ybar component, flagged
  separately).
  Segment of a mechanism = the segment names of the steps containing all circuit fault locations
  merged into that signature (in time order, joined with "|"; tick 0 = input, tick t >= 1 = step
  t-1, see params["step_labels"]).
  n3 uses a 64-bit linear hash prescreen + exact-dict confirmation (no false negatives); totals
  reconciled three ways against distance.exact_low_weight (pure dict) and plog. P4 follows plog's
  pair-splitting method (valid when wt1 = wt2 = 0), additionally classified by ring count, with
  per-segment marginal weights for each class.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "route2_verify"

from checks.distance import exact_low_weight, plog_run, signatures  # noqa: E402
from core.codes import BCCode, embedding  # noqa: E402
from core.detectors import anchor_basis  # noqa: E402
from core.double_check import gauge_fix, plan_check, step_table  # noqa: E402
from routes.route2 import P_INIT_STEANE_CULTIVATION, build_route2  # noqa: E402

NOISE = ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR", "Y_ERROR", "E(", "PAULI_CHANNEL")


def _rel(version: str) -> dict:
    """stim_ref always uses the relative frame (see the E3 conventions in the module
    docstring)."""
    return dict(_ref_frame="rel") if version == "stim_ref" else {}


def peak_mb() -> float | None:
    if resource is None:                    # not available on Windows
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


# ---------------------------------------------------------------- segment names and ring counts ----
def segment(labels: list[str], tick: int) -> str:
    if tick == 0:
        return "input"
    if tick - 1 >= len(labels):
        return "final"
    lab = labels[tick - 1]
    if lab.startswith("bc7:"):
        return "bc7"
    if lab.startswith("bc13r"):
        r = int(lab[5:lab.index(":")])
        if r == 1:
            return "bc13r1:reset(interface)" if lab.endswith(":reset") else "bc13r1"
        return "bc13r>=2"
    return lab                                   # latency / check:<substep>


def ring_count(obs: int, l: int, version: str) -> tuple[int, bool]:
    """Returns (number of nontrivial rings, whether the interpretation containing a prod-Ybar
    component was taken)."""
    R = 2 * l
    if version in ("stim", "clifft"):
        return bin(obs).count("1"), False
    A, Bd = obs & ((1 << R) - 1), obs >> R
    cnt = []
    for c0 in (0, 1):
        c = 0
        for r in range(R):
            b = c0 if r == 0 else (((Bd >> (r - 1)) & 1) ^ c0)
            c += ((A >> r) & 1) | b
        cnt.append(c)
    return min(cnt), cnt[1] < cnt[0]


def sig_segments(circ, labels) -> dict:
    """signature -> segment span: the segments (in time order, deduplicated; <= 2 joined with "|",
    more recorded as first...last) of the steps containing all circuit fault locations merged into
    that signature."""
    order = {}
    out = {}
    for e in circ.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
        det = obs = 0
        for t in e.dem_error_terms:
            tt = t.dem_target
            if tt.is_relative_detector_id():
                det ^= 1 << tt.val
            elif tt.is_logical_observable_id():
                obs ^= 1 << tt.val
        ticks = sorted({loc.tick_offset for loc in e.circuit_error_locations})
        segs = list(dict.fromkeys(segment(labels, t) for t in ticks))
        out[(det, obs)] = "|".join(segs) if len(segs) <= 2 else f"{segs[0]}…{segs[-1]}"
    return out


def _hashes(d: list[int], ndet: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    R = rng.integers(0, 2 ** 63, size=ndet, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    H = np.zeros(len(d), np.uint64)
    for i, x in enumerate(d):
        h = np.uint64(0)
        while x:
            b = x & -x
            h ^= R[b.bit_length() - 1]
            x ^= b
        H[i] = h
    return H


# ---------------------------------------------------------------- E3 enumeration ----
def enumerate_low(P: dict, segs: dict, l: int, version: str, ndet: int, do_p4: bool = True) -> dict:
    keys = [k for k in P if k[0] != 0]
    d = [k[0] for k in keys]
    lg = [k[1] for k in keys]
    p = np.array([P[k] for k in keys])
    sg = [segs.get(k, "?") for k in keys]
    n = len(d)
    H = _hashes(d, ndet)
    bydet: dict = {}
    for i, x in enumerate(d):
        bydet.setdefault(x, []).append(i)
    Hs = np.unique(H)
    n3c, P3c, prodY3 = Counter(), defaultdict(float), Counter()
    segc: dict = defaultdict(lambda: [0, 0.0])
    witness = {}
    for i in range(n - 2):
        x = H[i + 1:] ^ H[i]
        pos = np.searchsorted(Hs, x)
        pos[pos >= len(Hs)] = len(Hs) - 1
        for jj in np.nonzero(Hs[pos] == x)[0].tolist():
            j = i + 1 + jj
            for k in bydet.get(d[i] ^ d[j], ()):
                if k > j:
                    o = lg[i] ^ lg[j] ^ lg[k]
                    if o:
                        c, y = ring_count(o, l, version)
                        w = float(p[i] * p[j] * p[k])
                        n3c[c] += 1
                        P3c[c] += w
                        prodY3[c] += int(y)
                        s = segc[(c, tuple(sorted((sg[i], sg[j], sg[k]))))]
                        s[0] += 1
                        s[1] += w
                        witness.setdefault(c, [dict(dets=[b for b in range(ndet) if (d[t] >> b) & 1],
                                                    obs=lg[t], seg=sg[t]) for t in (i, j, k)])
    out = dict(n3_total=sum(n3c.values()), P3_total=sum(P3c.values()),
               n3_by_rings={c: n3c[c] for c in sorted(n3c)}, P3_by_rings={c: P3c[c] for c in sorted(P3c)},
               n3_prodY_by_rings={c: prodY3[c] for c in sorted(prodY3)},
               n3_segments=[dict(rings=c, segs=list(s), n=v[0], P=v[1])
                            for (c, s), v in sorted(segc.items(), key=lambda kv: -kv[1][1])],
               n3_witness=witness)
    if do_p4:
        out.update(_p4(d, lg, p, H, sg, l, version))
    return out


def _p4(d, lg, p, H, sg, l, version, NB: int = 16) -> dict:
    n = len(d)
    shift = np.uint64(60)
    P4c, n4c = defaultdict(float), defaultdict(float)
    segm: dict = defaultdict(lambda: defaultdict(float))
    for b in range(NB):
        hs_l, i_l, j_l = [], [], []
        for i in range(n - 1):
            x = H[i + 1:] ^ H[i]
            sel = np.nonzero((x >> shift).astype(np.int64) == b)[0]
            if sel.size:
                hs_l.append(x[sel])
                i_l.append(np.full(sel.size, i, np.int32))
                j_l.append((sel + i + 1).astype(np.int32))
        hs, ii, jj = np.concatenate(hs_l), np.concatenate(i_l), np.concatenate(j_l)
        del hs_l, i_l, j_l
        o = np.argsort(hs, kind="stable")
        hs, ii, jj = hs[o], ii[o], jj[o]
        brk = np.nonzero(hs[1:] != hs[:-1])[0] + 1
        st = np.concatenate(([0], brk))
        en = np.concatenate((brk, [hs.size]))
        for r in np.nonzero(en - st >= 2)[0].tolist():
            byv: dict = {}
            for t in range(st[r], en[r]):
                a, c = int(ii[t]), int(jj[t])
                byv.setdefault(d[a] ^ d[c], {}).setdefault(lg[a] ^ lg[c], []).append((a, c, float(p[a] * p[c])))
            for g in byv.values():
                if len(g) < 2:
                    continue
                vals = list(g.items())
                S = [sum(x[2] for x in v) for _, v in vals]
                for u in range(len(vals)):
                    for w in range(u + 1, len(vals)):
                        cls, _ = ring_count(vals[u][0] ^ vals[w][0], l, version)
                        P4c[cls] += S[u] * S[w] / 3
                        n4c[cls] += len(vals[u][1]) * len(vals[w][1]) / 3
                        for (lst, other) in ((vals[u][1], S[w]), (vals[w][1], S[u])):
                            for a, c, pp in lst:
                                segm[cls][sg[a]] += pp * other
                                segm[cls][sg[c]] += pp * other
        del hs, ii, jj
    marg = {}
    for cls, m in segm.items():
        tot = sum(m.values())
        marg[cls] = {k: round(v / tot, 4) for k, v in sorted(m.items(), key=lambda kv: -kv[1])}
    return dict(P4_total=sum(P4c.values()), n4_total=sum(n4c.values()),
                P4_by_rings={c: P4c[c] for c in sorted(P4c)}, n4_by_rings={c: n4c[c] for c in sorted(n4c)},
                P4_segment_share_by_rings={c: marg[c] for c in sorted(marg)})


def e3_one(l: int, version: str, tree: str, latency: int, rounds13: int, p: float = 1e-3, do_p4: bool = True,
           do_plog: bool = True, schedule: str = "sync") -> dict:
    t0 = time.time()
    sw = build_route2(check="single", p=p, p_init=0.0, l=l, rounds13=rounds13, tree=tree, latency_steps=latency, version=version,
                      schedule=schedule, **_rel(version))
    c = sw.circuit
    dem = c.detector_error_model(decompose_errors=False)
    P = signatures(dem)
    segs = sig_segments(c, sw.params["step_labels"])
    t1 = time.time()
    ex = exact_low_weight(P)
    t2 = time.time()
    en = enumerate_low(P, segs, l, version, dem.num_detectors, do_p4)
    t3 = time.time()
    r = dict(l=l, version=version, tree=tree, schedule=schedule, check_steps=sw.params["check_steps"],
             latency_steps=latency, rounds13=rounds13, p=p, p_init=0.0,
             num_detectors=dem.num_detectors, n_sig=ex["n_sig"], wt1=ex["wt1"], wt2=ex["wt2"],
             n3_dict=ex["n3"], P3_dict=ex["P3"], **en,
             t_build_s=round(t1 - t0, 1), t_dict_s=round(t2 - t1, 1), t_enum_s=round(t3 - t2, 1))
    r["n3_agree_hash_vs_dict"] = bool(en["n3_total"] == ex["n3"] and abs(en["P3_total"] - ex["P3"]) <= 1e-9 * ex["P3"])
    if do_plog:
        t4 = time.time()
        pl = plog_run(c)
        r["plog"] = dict(pl, t_s=round(time.time() - t4, 1))
        r["plog_agree"] = bool(pl["n3"] == ex["n3"] and abs(pl["P3"] - ex["P3"]) <= 1e-9 * ex["P3"]
                               and pl["n_sig"] == ex["n_sig"]
                               and (not do_p4 or abs(pl["P4"] - en["P4_total"]) <= 1e-9 * max(pl["P4"], 1e-300)))
    r["peak_MB"] = peak_mb()
    return r


# ---------------------------------------------------------------- E4 c-prime ----
def e4_one(l: int, version: str, tree: str, rounds13: int, p: float = 1e-3, p_init: float = P_INIT_STEANE_CULTIVATION,
           schedule: str = "sync"):
    swE = build_route2(check="single", p=0.0, p_init=p_init, l=l, rounds13=rounds13, tree=tree, version=version, schedule=schedule,
                       **_rel(version))
    PE = signatures(swE.circuit.detector_error_model(decompose_errors=False))
    sw = build_route2(check="single", p=p, p_init=0.0, l=l, rounds13=rounds13, tree=tree, version=version, schedule=schedule,
                      **_rel(version))
    PF = signatures(sw.circuit.detector_error_model(decompose_errors=False))
    bydet: dict = {}
    for k in PF:
        bydet.setdefault(k[0], []).append(k)
    layer = sw.detector_layer
    rows = []
    for (dE, oE), pE in sorted(PE.items(), key=lambda kv: kv[0][1]):
        dets = [b for b in range(len(layer)) if (dE >> b) & 1]
        one = [k for k in bydet.get(dE, []) if oE ^ k[1]]
        n2, s2 = 0, 0.0
        cls = Counter()
        for k1 in PF:
            for k2 in bydet.get(k1[0] ^ dE, ()):
                if k2 > k1 and (oE ^ k1[1] ^ k2[1]):
                    n2 += 1
                    s2 += PF[k1] * PF[k2]
                    cls[ring_count(oE ^ k1[1] ^ k2[1], l, version)[0]] += 1
        rows.append(dict(E_obs=oE, E_prob=pE, E_dets=dets, E_det_layers=sorted({int(layer[b]) for b in dets}),
                         E_rings=ring_count(oE, l, version)[0], n_E_plus_1=len(one), n_E_plus_2=n2,
                         sum_p_E_plus_2=s2, residual_est=pE * s2, E_plus_2_total_rings=dict(sorted(cls.items()))))
    return dict(l=l, version=version, tree=tree, schedule=schedule, rounds13=rounds13, p=p, p_init=p_init, n_E=len(PE),
                per_ring=rows, total_residual=sum(r["residual_est"] for r in rows),
                c_prime_mean=float(np.mean([r["sum_p_E_plus_2"] for r in rows])) / p ** 2)


# ---------------------------------------------------------------- B feedforward ----
def ff_report(l: int) -> dict:
    import stim
    c7 = BCCode(l, 7)
    D1 = anchor_basis(c7.H, c7.steane_stabilizer_vectors())
    gf = gauge_fix(c7, D1)
    colw = D1.sum(0)
    r = dict(l=l, n_checks_per_type=c7.nchk, I1_rows_per_type=int(D1.shape[0]), dim_V=len(gf.gens),
             gen_weights=dict(sorted(Counter(len(g) for g in gf.gens).items())),
             record_fix_weights=dict(sorted(Counter(len(v) for v in gf.rec_fix.values()).items())),
             n_records_driving_fix=len(gf.rec_fix), max_fix_weight=max(len(v) for v in gf.rec_fix.values()),
             D1_min_column_weight=int(colw.min()),
             note="every BC7 check record appears in some row of I1 (column weight "
                  ">= 1) => a single BC7 measurement error must be detected at layer 1")
    # circuit check: keep only the pre-measurement flip noise of the BC7 measurement step and see
    # whether every mechanism fires layer 1
    for v in ("stim",):
        sw = build_route2(check="single", p=1e-3, p_init=0.0, l=l, rounds13=2, version=v, schedule="sync")
        labels = sw.params["step_labels"]
        tm = labels.index("bc7:meas") + 1
        tick, keep = 0, []
        for line in str(sw.circuit).splitlines():
            if line.startswith("TICK"):
                tick += 1
            if line.startswith(NOISE) and not (tick == tm and line.startswith(("X_ERROR", "Z_ERROR"))):
                continue
            keep.append(line)
        dem = stim.Circuit("\n".join(keep)).detector_error_model(decompose_errors=False)
        lay = sw.detector_layer
        rows = []
        for e in dem.flattened():
            if e.type != "error":
                continue
            ds = [t.val for t in e.targets_copy() if t.is_relative_detector_id()]
            rows.append(Counter(int(lay[x]) for x in ds))
        r["bc7_meas_error_mechanisms"] = len(rows)
        r["all_hit_layer1"] = all(c[1] > 0 for c in rows)
        r["layers_hit_hist"] = dict(sorted(Counter(str(sorted(c)) for c in rows).items()))
        r["dets_downstream_of_layer1_mean"] = float(np.mean([sum(v for k, v in c.items() if k > 1) for c in rows]))
    return r


# ---------------------------------------------------------------- E1 p=0 ----
def _stim_det(circ, shots=400, seed=1):
    d, o = circ.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return int(d.any(1).sum()), int(o.any(1).sum())


def _drop(text: str, pred) -> str:
    return "\n".join(x for x in text.splitlines() if not pred(x)) + "\n"


def _drop_last_layer(text: str, gate: str) -> str:
    lines = text.splitlines()
    idx = max(i for i, x in enumerate(lines) if x.startswith(gate + " ") and "rec" not in x)
    return "\n".join(lines[:idx] + lines[idx + 1:]) + "\n"


def _drop_first_layer(text: str, gate: str) -> str:
    lines = text.splitlines()
    idx = min(i for i, x in enumerate(lines) if x.startswith(gate + " "))
    return "\n".join(lines[:idx] + lines[idx + 1:]) + "\n"


def e1(schedule: str = "sync") -> dict:
    import stim
    out = dict(schedule=schedule, stim=[], negative=[])
    for l in (3, 5):
        for v in ("stim", "stim_ref"):
            for tree in ("ring", "flat"):
                for lat in (0, 1):
                    sw = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=7, tree=tree, latency_steps=lat, version=v,
                                      schedule=schedule, **_rel(v))
                    nd, no = _stim_det(sw.circuit)
                    out["stim"].append(dict(l=l, version=v, tree=tree, latency=lat, shots=400, shots_any_det=nd,
                                            shots_any_obs=no, num_detectors=sw.num_detectors,
                                            layers=np.bincount(sw.detector_layer).tolist()[1:]))
        sw = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=7, version="stim", schedule=schedule)
        t = str(sw.circuit)
        for name, txt in (("drop_final_S_DAG", _drop_last_layer(t, "S_DAG")),
                          ("drop_feedforward", _drop(t, lambda x: "rec[" in x and x.startswith(("CX ", "CZ ")))),
                          ("drop_front_S", _drop_first_layer(t, "S"))):
            nd, no = _stim_det(stim.Circuit(txt))
            out["negative"].append(dict(l=l, version="stim", control=name, shots=400, shots_any_det=nd,
                                        shots_any_obs=no))
        swa = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=7, version="stim", _ablate="no_ff_v2anchor",
                           schedule=schedule)
        nd, no = _stim_det(swa.circuit)
        out["negative"].append(dict(l=l, version="stim", control="no_ff_v2anchor (S-proxy blind spot: "
                                    "should still be deterministic)", shots=400, shots_any_det=nd, shots_any_obs=no))
    return out


# ---------------------------------------------------------------- E2 census ----
def e2(l: int = 5, latency: int = 0, tree: str = "ring") -> dict:
    sw = build_route2(check="single", p=1e-3, p_init=P_INIT_STEANE_CULTIVATION, l=l, rounds13=3, tree=tree, latency_steps=latency,
                      version="stim", schedule="sync")
    labels = sw.params["step_labels"]
    c13 = BCCode(l, 13)
    c7 = BCCode(l, 7)
    cols, bell = embedding(l)
    n13, k13 = c13.n, c13.nchk
    cat = {}
    for q in cols:
        cat[int(q)] = "data7(BC7 data)"
    for a, b in bell:
        cat[a], cat[b] = "bell_a", "bell_b"
    for c in range(k13):
        cat[n13 + c] = "xanc7" if c < c7.nchk else "xanc13"
        cat[n13 + k13 + c] = "zanc7" if c < c7.nchk else "zanc13"
    for k in range(c7.n - 1):
        cat[n13 + 2 * k13 + k] = "partner"

    def seg(lab):
        if lab.startswith("bc7:"):
            return "bc7"
        if lab.startswith("check:"):
            return "check"
        if lab == "bc13r1:reset":
            return "interface(bc13r1:reset)"
        if lab.startswith("bc13r"):
            return lab.split(":")[0]
        return lab

    idle = defaultdict(Counter)       # seg -> Counter(q)
    gate1 = defaultdict(Counter)
    tick = 0
    touched: set = set()
    for line in str(sw.circuit).splitlines():
        if line.startswith("TICK"):
            tick += 1
            touched = set()
            continue
        if tick == 0 or tick > len(labels):
            continue
        name = line.split(None, 1)[0].split("(")[0]
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS"):
            continue
        tg = [int(x) for x in line.split()[1:] if x.isdigit()]
        if name == "DEPOLARIZE1":
            for q in tg:
                (gate1 if q in touched else idle)[seg(labels[tick - 1])][q] += 1
        elif not line.startswith(NOISE) and "rec[" not in line:      # noiseless classical controlled Paulis are not operations
            touched.update(tg)
    table = []
    segs = list(dict.fromkeys(seg(x) for x in labels))
    steps = Counter(seg(x) for x in labels)
    for s in segs:
        for cname in sorted(set(cat.values())):
            qs = [q for q, c in cat.items() if c == cname]
            v = [idle[s][q] for q in qs]
            g = [gate1[s][q] for q in qs]
            if max(v) or max(g):
                table.append(dict(segment=s, steps=steps[s], category=cname, n_qubits=len(qs), idle_min=min(v),
                                  idle_max=max(v), gate_dep1_min=min(g), gate_dep1_max=max(g)))
    plan = plan_check(c7, _lay7(l), tree, n13 + 2 * k13)
    return dict(l=l, tree=tree, latency_steps=latency, rounds13=3, step_labels=labels, table=table,
                check_step_table=step_table(plan, c7.n))


def _lay7(l):
    from core.rounds import SyndromeLayout
    c7, c13 = BCCode(l, 7), BCCode(l, 13)
    cols, _ = embedding(l)
    n13, k13 = c13.n, c13.nchk
    return SyndromeLayout(c7, data=[int(x) for x in cols], xanc=[n13 + c for c in range(c7.nchk)],
                          zanc=[n13 + k13 + c for c in range(c7.nchk)])


# ---------------------------------------------------------------- noise budget (layer-2 discard sources) ----
def _qubit_cat(l: int, n_partners: int) -> dict:
    c13, c7 = BCCode(l, 13), BCCode(l, 7)
    cols, bell = embedding(l)
    n13, k13 = c13.n, c13.nchk
    cat = {int(q): "data7" for q in cols}
    for a, b in bell:
        cat[a] = cat[b] = "bell"
    for c in range(k13):
        cat[n13 + c] = cat[n13 + k13 + c] = "anc7" if c < c7.nchk else "anc13"
    for k in range(n_partners):
        cat[n13 + 2 * k13 + k] = "partner"
    return cat


def budget(l: int = 5, tree: str = "ring", latency: int = 0, shots: int = 0, schedule: str = "sync") -> dict:
    """Noise budget of the layer-2 (check) discards (stim surrogate, rounds13 = 1, p_init as usual).
    (a) idle DEP1 location counts by (step name, qubit category) (check segment +/- one segment on
        each side);
    (b) sum-p budget: non-decomposed DEM mechanisms flipping a layer-2 detector and no layer-1
        detector (i.e. passing layer 1 then discarded at layer 2), probability per circuit location
        (DEP1 component p/3, DEP2 component p/15, flips p, E its argument), aggregated by
        (step name, noise kind, qubit category); exp(-sum) is a rough conditional layer-2 retention
        estimate, alongside the exact per-mechanism prod(1-P_mech) (independence approximation) and
        (with shots > 0) a measurement;
    (c) lone_single_flag: total probability of mechanisms flipping exactly one partner detector and
        nothing else (in the rounds13 = 1 circuit, including BC13 round 1 and the final differences
        untouched -- a pure false alarm on the flag, harmless to the data); lone_root_only the same
        for the root MX alone."""
    sw = build_route2(check="single", l=l, tree=tree, latency_steps=latency, version="stim", rounds13=1, schedule=schedule)
    labels = sw.params["step_labels"]
    cat = _qubit_cat(l, sw.params["n_partners"])
    for q in sw.params.get("accumulators", []):          # pipe: r1 (auxiliary) and r2 (d0's partner) recorded as accumulators
        cat[q] = "acc"
    circ = sw.circuit
    layer = sw.detector_layer
    # (a) per-step touched sets and idle locations
    touched = defaultdict(set)
    idle_cnt = defaultdict(Counter)
    tick = 0
    for line in str(circ).splitlines():
        if line.startswith("TICK"):
            tick += 1
            continue
        name = line.split(None, 1)[0].split("(")[0]
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS") or "rec[" in line:
            continue
        tg = [int(x) for x in line.split()[1:] if x.isdigit()]
        if name == "DEPOLARIZE1":
            for q in tg:
                if q not in touched[tick]:
                    idle_cnt[tick][cat.get(q, "?")] += 1
        elif not line.startswith(NOISE):
            touched[tick].update(tg)

    def lab(t):
        return "input" if t == 0 else (labels[t - 1] if t - 1 < len(labels) else "final")

    idle_rows = []
    for t in range(1, len(labels) + 1):
        L = labels[t - 1]
        if L.startswith("check:") or L in ("bc7:meas", "bc13r1:reset", "latency"):
            idle_rows.append(dict(step=t, label=L, **dict(idle_cnt[t])))
    # (b) sum-p budget
    P = defaultdict(float)
    mech_p = []
    l1 = set(np.nonzero(layer == 1)[0].tolist())
    l2 = set(np.nonzero(layer == 2)[0].tolist())
    l2_root = int(np.nonzero(layer == 2)[0][0])
    lone_p = {False: 0.0, True: 0.0}
    for e in circ.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
        dets = {t.dem_target.val for t in e.dem_error_terms if t.dem_target.is_relative_detector_id()}
        if not (dets & l2) or (dets & l1):
            continue
        lone = len(dets) == 1 and not any(t.dem_target.is_logical_observable_id() for t in e.dem_error_terms)
        pm = 0.0
        for loc in e.circuit_error_locations:
            it = loc.instruction_targets
            g, a = it.gate, it.args[0] if it.args else 0.0
            pr = {"DEPOLARIZE1": a / 3, "DEPOLARIZE2": a / 15}.get(g, a)
            qs = [tt.gate_target.value for tt in it.targets_in_range]
            t = loc.tick_offset
            if g == "DEPOLARIZE1":
                kind = "gate1" if qs[0] in touched[t] else "idle"
            else:
                kind = {"DEPOLARIZE2": "cx", "X_ERROR": "flip", "Z_ERROR": "flip"}.get(g, g)
            P[(lab(t), kind, "+".join(sorted({cat.get(q, "?") for q in qs})))] += pr
            pm += pr
        mech_p.append(pm)
        if lone:
            lone_p[next(iter(dets)) == l2_root] += pm
    tot = sum(P.values())
    seg_rows = sorted(([k[0], k[1], k[2], v] for k, v in P.items()), key=lambda r: -r[3])
    by = lambda f: {k: round(v, 5) for k, v in sorted(_agg(P, f).items(), key=lambda kv: -kv[1])}
    out = dict(l=l, tree=tree, schedule=sw.params["schedule"], latency=latency, check_steps=sum(x.startswith("check:") for x in labels),
               idle_by_step=idle_rows,
               idle_check_total={c: sum(r.get(c, 0) for r in idle_rows if r["label"].startswith("check:"))
                                 for c in ("data7", "partner", "acc", "anc7", "bell", "anc13")},
               sum_p_layer2=round(tot, 5), est_exp=float(np.exp(-tot)),
               est_prod=float(np.prod([1 - x for x in mech_p])),
               lone_single_flag=round(lone_p[False], 5), lone_root_only=round(lone_p[True], 5),
               by_kind=by(lambda k: k[1]), by_cat=by(lambda k: k[2]),
               by_kind_cat=by(lambda k: f"{k[1]}:{k[2]}"),
               by_step=by(lambda k: k[0]),
               by_check_step_kind_cat=by(lambda k: f"{k[0]}|{k[1]}:{k[2]}" if k[0].startswith("check:") else "pre/post"),
               top=[[a, b, c, round(v, 6)] for a, b, c, v in seg_rows[:40]])
    if shots:
        d = circ.compile_detector_sampler(seed=20261018).sample(shots)
        out["measured"] = retention(d, layer)
    return out


def _agg(P, f):
    o = defaultdict(float)
    for k, v in P.items():
        o[f(k)] += v
    return o


# ---------------------------------------------------------------- E6 stim retention ----
def retention(det: np.ndarray, layer: np.ndarray) -> dict:
    out, keep = {}, np.ones(det.shape[0], bool)
    for L in (1, 2, 3):
        hit = det[:, layer == L].any(1)
        cond = float((~hit[keep]).mean()) if keep.any() else float("nan")
        keep &= ~hit
        out[f"layer{L}"] = dict(conditional=cond, cumulative=float(keep.mean()))
    return out


def e6(shots: int = 200_000, schedule: str = "sync", ls=(3, 5), trees=("ring", "flat"), lats=(0, 1)) -> dict:
    rows = []
    for l in ls:
        for tree in trees:
            for lat in lats:
                t0 = time.time()
                sw = build_route2(check="single", l=l, tree=tree, latency_steps=lat, version="stim", schedule=schedule)
                d, o = sw.circuit.compile_detector_sampler(seed=20261018).sample(shots, separate_observables=True)
                r = retention(d, sw.detector_layer)
                keep = ~d[:, sw.postselect_mask].any(1)
                rows.append(dict(l=l, tree=tree, schedule=schedule, check_steps=sw.params["check_steps"],
                                 latency=lat, shots=shots, p=1e-3, p_init=P_INIT_STEANE_CULTIVATION,
                                 rounds13=7, **r, kept=int(keep.sum()),
                                 kept_raw_obs_any_flip_undecoded=int(o[keep].any(1).sum()), t_s=round(time.time() - t0, 1)))
    return dict(version="stim (S proxy)", rows=rows)


# ---------------------------------------------------------------- E5 clifft ----
def e5(shots: int = 100, l_run: int = 3) -> dict:
    import clifft
    out = dict(compile=[], noiseless=[], negative=[], sampling=None)
    for l in (3, 5):
        sw = build_route2(check="single", p=1e-3, l=l, rounds13=7, version="clifft", schedule="sync")
        t = time.time()
        prog = clifft.compile(sw.circuit, postselection_mask=sw.postselect_mask.astype(np.uint8).tolist())
        out["compile"].append(dict(l=l, peak_active_width=int(prog.peak_active_width), compile_s=round(time.time() - t, 2),
                                   num_qubits=sw.num_qubits, amplitudes_GB=round(16 * 2 ** prog.peak_active_width / 1e9, 2)))
        # step holding the width peak: compile truncated texts segment by segment
        lines = sw.circuit.splitlines()
        labels = sw.params["step_labels"]
        ticks = [i for i, x in enumerate(lines) if x.startswith("TICK")]
        widths = []
        for k in range(1, len(ticks)):
            txt = "\n".join(x for x in lines[:ticks[k]] if not x.startswith(("DETECTOR", "OBSERVABLE"))) + "\n"
            widths.append(int(clifft.compile(txt, hir_passes=None).peak_active_width))
        first_peak = next(k for k, w in enumerate(widths) if w == max(widths))
        out["compile"][-1]["width_by_step_first_peak"] = dict(step=labels[first_peak], width=widths[first_peak],
                                                             widths_check=[(labels[k], widths[k]) for k in range(len(widths))
                                                                           if labels[k].startswith("check")][:4])
    # p=0 live run and negative controls (l=3)
    sw0 = build_route2(check="single", p=0.0, p_init=0.0, l=l_run, rounds13=1, version="clifft", schedule="sync")
    allmask = [1] * sw0.num_detectors
    t = time.time()
    prog = clifft.compile(sw0.circuit, postselection_mask=allmask, hir_passes=None)
    r = clifft.sample_survivors(prog, shots=20, seed=1, threads=1)
    out["noiseless"].append(dict(l=l_run, rounds13=1, shots=20, discards=int(r.discards), logical_errors=int(r.logical_errors),
                                 s_per_shot=round((time.time() - t) / 20, 2)))
    txt = sw0.circuit
    for name, tt, mask in (("drop_final_TPP_DAG", _drop(txt, lambda x: x.startswith("TPP_DAG")), allmask),
                           ("drop_check_front_T", _drop_first_layer(txt, "T"), allmask),
                           ("no_ff_v2anchor", build_route2(check="single", p=0.0, p_init=0.0, l=l_run, rounds13=1, version="clifft",
                                                           _ablate="no_ff_v2anchor", schedule="sync").circuit, allmask)):
        prog = clifft.compile(tt, postselection_mask=mask, hir_passes=None)
        r = clifft.sample_survivors(prog, shots=20, seed=2, threads=1)
        out["negative"].append(dict(l=l_run, control=name, shots=20, discards=int(r.discards),
                                    logical_errors=int(r.logical_errors)))
    # noisy sampling (l=3, mask = layer 1, keep_records gives per-layer numbers)
    if shots:
        sw = build_route2(check="single", p=1e-3, l=l_run, rounds13=7, version="clifft", schedule="sync")
        prog = clifft.compile(sw.circuit, postselection_mask=(sw.detector_layer <= 1).astype(np.uint8).tolist())
        t = time.time()
        r = clifft.sample_survivors(prog, shots=shots, seed=5, keep_records=True, threads=1)
        dt = time.time() - t
        det = np.asarray(r.detectors, bool)
        obs = np.asarray(r.observables, bool)
        lay = sw.detector_layer
        k1 = r.passed_shots / r.total_shots
        h2 = det[:, lay == 2].any(1)
        h3 = det[:, lay == 3].any(1)
        keep = ~h2 & ~h3
        out["sampling"] = dict(l=l_run, shots=shots, p=1e-3, p_init=P_INIT_STEANE_CULTIVATION, rounds13=7,
                               layer1=dict(conditional=k1, cumulative=k1),
                               layer2=dict(conditional=float((~h2).mean()), cumulative=k1 * float((~h2).mean())),
                               layer3=dict(conditional=float((~h3[~h2]).mean()), cumulative=k1 * float(keep.mean())),
                               kept=int(keep.sum()), kept_raw_obs_any_flip_undecoded=int(obs[keep].any(1).sum()),
                               s_per_shot=round(dt / shots, 3))
    return out


def e5_hook(l: int = 3, shots: int = 12) -> dict:
    """Are whole-ring X hooks harmless under true T: a p=0 clifft circuit with X inserted after the
    check's front T layer (whole ring / two whole rings / half ring / none), full postselection.
    The S surrogate records a whole-ring X as Ybar_r (stim_ref's wt1 is exactly this class); under
    true T it should be prod T_DAG X T = Hbar_XY,r (a Tbar stabilizer)."""
    import clifft
    sw = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=1, version="clifft", schedule="sync")
    c7 = BCCode(l, 7)
    cols, _ = embedding(l)
    lines = sw.circuit.splitlines()
    k = min(i for i, x in enumerate(lines) if x.startswith("T "))
    ring = lambda d: [int(cols[q]) for q in c7.ring_qubits(c7.rings()[d])]
    out = {}
    for name, qs in (("whole_ring0", ring(0)), ("whole_rings01", ring(0) + ring(1)), ("half_ring0_4q", ring(0)[:4]),
                     ("none", [])):
        L = lines[:k + 1] + (["X " + " ".join(map(str, qs))] if qs else []) + lines[k + 1:]
        prog = clifft.compile("\n".join(L) + "\n", postselection_mask=[1] * sw.num_detectors, hir_passes=None)
        r = clifft.sample_survivors(prog, shots=shots, seed=3, threads=1)
        out[name] = dict(shots=shots, discards=int(r.discards), logical_errors=int(r.logical_errors),
                         observable_ones=[int(x) for x in r.observable_ones])
    return dict(l=l, rows=out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["ff", "e1", "e2", "e3", "e4", "e5", "e5_hook", "e6", "budget"])
    ap.add_argument("--out", type=str, default=str(OUT), help=f"output directory (default {OUT}); an existing json of the same name is refused")
    ap.add_argument("--l", type=int, default=5)
    ap.add_argument("--version", default="stim")
    ap.add_argument("--tree", default="ring")
    ap.add_argument("--latency", type=int, default=0)
    ap.add_argument("--rounds13", type=int, default=2)
    ap.add_argument("--no-p4", action="store_true")
    ap.add_argument("--no-plog", action="store_true")
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--schedule", default="sync")
    a = ap.parse_args()
    name = a.task if a.task != "e3" else f"e3_l{a.l}_{a.version}_{a.tree}_lat{a.latency}_r{a.rounds13}"
    if a.schedule != "sync" and a.task in ("e1", "e3", "e4", "e6", "budget"):
        a.tag = f"_{a.schedule}" + a.tag
    if a.task == "budget":
        name = f"budget_l{a.l}_{a.tree}_lat{a.latency}"
    name += a.tag
    dest = Path(a.out) / f"{name}.json"
    if dest.exists():                      # results convention: refuse to overwrite (checked before computing)
        print(f"[abort] output already exists: {dest} (use --tag or --out; no overwriting)", file=sys.stderr)
        return 2
    t0 = time.time()
    if a.task == "ff":
        r = dict(rows=[ff_report(l) for l in (3, 5)])
    elif a.task == "e1":
        r = e1(a.schedule)
    elif a.task == "e2":
        r = dict(rows=[e2(5, 0), e2(5, 1), e2(3, 0)])
    elif a.task == "e3":
        r = e3_one(a.l, a.version, a.tree, a.latency, a.rounds13, do_p4=not a.no_p4, do_plog=not a.no_plog,
                   schedule=a.schedule)
    elif a.task == "e4":
        r = dict(rows=[e4_one(a.l, v, a.tree, a.rounds13, schedule=a.schedule) for v in ("stim", "stim_ref")])
    elif a.task == "e5":
        r = e5(100 if a.shots is None else a.shots)
    elif a.task == "e5_hook":
        r = e5_hook(3, 12 if a.shots is None else a.shots)
    elif a.task == "budget":
        r = budget(a.l, a.tree, a.latency, 0 if a.shots is None else a.shots, schedule=a.schedule)
    else:
        r = e6(200_000 if a.shots is None else a.shots, a.schedule)
    r = dict(r) if isinstance(r, dict) else r
    r["t_total_s"] = round(time.time() - t0, 1)
    r["peak_MB"] = peak_mb()
    txt = json.dumps(r, ensure_ascii=False, indent=1, default=str)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if dest.exists():                      # written by another process while computing: still no overwriting (print the result first)
        print(txt[:3000])
        print(f"[abort] output already exists: {dest} (use --tag or --out; no overwriting)", file=sys.stderr)
        return 2
    dest.write_text(txt + "\n")
    print(txt[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
