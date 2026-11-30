# -*- coding: utf-8 -*-
"""Settlement of formal batches: reads the chunks of a run directory and produces the block error rate, per-ring
error rates, the block-level weighted failure rate, the per-state infidelity 1-F (per_ring_weighted),
retention-vs-error curves (tau sweep), and Wilson intervals.

  python settle.py <run_dir>             # writes <run_dir>/summary.json, curves.csv (+ acceptance_curve.png if matplotlib is installed)

Route 2 (manifest params.route == 2, chunk format in run/route2_magna.py) goes through write_summary_route2: the
only hard-postselection window is W = 3, the failure quantity is the per-shot exact conditional failure probability
fail_prob from magna, and the total retention and conditional failure rate (mean, sample standard error, and the
conservative Wilson 95%) are swept over the g_eff / g_eff_aug thresholds tau; relay_params_status is written at the
top of summary.json (a WARNING is added when it starts with "untuned").
  fail_prob = the probability that any of the 2ℓ ring T-basis readouts fails (block level; the exact
  counterpart of route-1 "weighted"); chunks additionally carry fail_prob_rings (the per-ring exact conditional
  1 - F_r), whose 2ℓ-ring average is per_ring_weighted (the exact version of route-1 per_ring_weighted; the
  paper's per-state infidelity 1 - F, Appendix E 2); the working point is chosen by fail_prob and the per-ring values are read at the same tau (as
  route 1 chooses working points by "any"); each point also lists the 2ℓ individual ring values ("rings"). The
  route-1 conventions follow.

Target state state (manifest params.state; a manifest without the key counts as T):
  T: the weights below (Z̄ -> 1, X̄/Ȳ -> 1/2).
  Y: per ring w_r = (X̄-type bit) XOR (Z̄-type bit) (X̄/Z̄ residuals -> 1, Ȳ -> 0;
  failure_metrics_wide(state="Y")), any = any ring with w_r = 1, per_ring = Σ w_r / 2ℓ, and the weighted
  per-ring counting table switches to acceptance_curve.RING_CLASS_WEIGHT_Y. Route 1 Y and route 2 Y
  (run/route2_stim.py: stim sampling + offline Relay decoding, chunks in the route-1 format, no exact magna
  probabilities, counting failure rates) both go through this counting settlement (Wilson 95%); route 2 Y needs
  decoding for windows W = 3..rounds13+2, while W = rounds13+3 is full hard postselection. A WARNING about p_init
  / Relay placeholders is written at the top of the summary.

Conventions (same as acceptance_curve.summarize; the only differences are that the observable count k is not
hard-coded to 12 and the residual masks are widened):
  For every hard-postselection window W: hard_keep = first_layer > W; soft keep <=> hard_keep and
  confidence >= tau.
  Total retention = #keep / N; conditional error rate = #fail(keep) / #keep, with a Wilson 95% interval.
  Failure conventions (resid = obs XOR Relay prediction, k bits):
    any                = any of the k observables mispredicted (block error rate, the primary convention;
                         thresholds and working points are chosen by it)
    weighted           = the block-level 1 − ∏_d(1 − w_d) of route1.stim_weighted_failure (block-level weighted
                         failure probability, for comparison, not the paper's 1-F; X̄X_R flip -> 1,
                         Z̄Z_R flip -> 1/2)
    per_ring           = number of failing rings / 2ℓ (per-ring error rate; the working point is chosen by any
                         and read at the same tau)
    per_ring_weighted  = Σ_d w_d / 2ℓ (the paper's per-state infidelity 1-F, Appendix E 2;
                         the working point is chosen by any)
  per_ring_counts: per-ring X/Y/Z class counts at the working point plus a uniformity check
  (acceptance_curve.ring_point, the original function reused).
  W >= R+1 (full hard postselection) needs no decoding: every kept sample has an all-zero syndrome, the raw obs
  are used directly, and consistency with the decoded residuals is verified.

Observable residual masks: chunks store raw_obs / resid as uint64 (bit j = observable j, k <= 64).
acceptance_curve.resid_bits / unpack_bits / failure_metrics / ring_class_codes use uint16 with k defaulting to
12, which route 2 (ℓ=5, 20 observables) cannot use - this file therefore carries its own wide-mask versions
(pack_mask / unpack_mask / failure_metrics_wide / ring_class_codes_wide); the shared module acceptance_curve is
left unchanged and its k-independent functions (sweep,
max_retention_at, per_ring_at, ring_events, ring_point, ...) are imported and reused directly.

Ring-to-observable correspondence: taken from the manifest's ring_pairs (verified at run creation by
acceptance_curve.observable_ring_layout from the circuit's OBSERVABLE_INCLUDE -> MPP supports and asserted to be
[(k, k + 2ℓ)]) and ring_labels (ring numbers from the circuit's observable description strings); the 6 rings are
not hard-coded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent                                   # switching/
DECODER_DIR = MODULE_ROOT.parent / "decoder_soft_output_filter"
for _p in (MODULE_ROOT, DECODER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from acceptance_curve import (PER_STATE_METRICS, RING_CLASS_DOCS, _select_index, max_retention_at,  # noqa: E402
                              per_ring_at, per_state_curve, ring_counts_top, ring_events, ring_point,
                              sorted_cumsum, sweep, wilson_interval, wilson_interval_vec)
from routes.route1 import STATES, ring_failure_weight, stim_weighted_failure  # noqa: E402

#: residual-mask dtype (the >= uint32 requirement; uint64 is used, so k <= 64)
MASK_DTYPE = np.uint64
MAX_OBSERVABLES = 64
TARGETS = [5e-6, 1e-5, 3e-5, 1e-4, 1e-3]
CONFIDENCES = ("g_eff", "g_eff_aug")
CURVE_METRICS = ("any", "weighted") + PER_STATE_METRICS


# =====================================================================================
# Wide masks (k <= 64)
# =====================================================================================
def pack_mask(bits: np.ndarray) -> np.ndarray:
    """(n, k) 0/1 -> uint64 bitmask (bit j = observable j). For k = 0..12 the values equal
    acceptance_curve.resid_bits."""
    b = np.asarray(bits, dtype=MASK_DTYPE)
    k = b.shape[1]
    if k > MAX_OBSERVABLES:
        raise ValueError(f"observable count {k} > {MAX_OBSERVABLES}; a uint64 mask cannot hold it")
    if k == 0:
        return np.zeros(b.shape[0], MASK_DTYPE)
    return np.bitwise_or.reduce(b << np.arange(k, dtype=MASK_DTYPE), axis=1).astype(MASK_DTYPE)


def resid_mask(obs: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """obs XOR pred -> uint64 residual mask."""
    return pack_mask(np.asarray(obs, np.uint8) ^ np.asarray(pred, np.uint8))


def unpack_mask(mask: np.ndarray, k: int) -> np.ndarray:
    """uint64 mask -> (n, k) uint8."""
    m = np.asarray(mask, dtype=MASK_DTYPE)
    return ((m[:, None] >> np.arange(k, dtype=MASK_DTYPE)) & MASK_DTYPE(1)).astype(np.uint8)


def _ring_bits(bits: np.ndarray, ring_pairs) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.asarray(ring_pairs, dtype=int).reshape(-1, 2)
    return bits[:, pairs[:, 0]].astype(bool), bits[:, pairs[:, 1]].astype(bool)


def failure_metrics_wide(mask: np.ndarray, k: int, ring_pairs, state: str = "T") -> dict:
    """Residual mask -> per-shot arrays {'any', 'weighted', 'per_ring', 'per_ring_weighted'} (the wide-mask,
    k-parameterized version of acceptance_curve.failure_metrics; weighted calls route1.stim_weighted_failure
    directly and requires ring_pairs = [(r, r + k/2)]).
    state (default "T" is bitwise unchanged): "Y" uses per-ring failure w_r = (X̄X_R bit) XOR (Z̄Z_R bit)
    (X̄/Z̄ residuals -> 1, Ȳ -> 0), and weighted / per_ring_weighted follow it; the Y weights are only 0/1, so
    any = any ring with w_r = 1 (= weighted) and per_ring = Σ w_r / 2ℓ (= per_ring_weighted) - the Ȳ residual is
    trivial for |Y⟩ and does not enter any."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    bits = unpack_mask(mask, k)
    nring = len(ring_pairs)
    if [tuple(map(int, p)) for p in ring_pairs] != [(r, r + nring) for r in range(nring)] or k != 2 * nring:
        raise ValueError(f"ring_pairs {ring_pairs} is not the [(r, r + k/2)] arrangement assumed by stim_weighted_failure")
    _, block_w = stim_weighted_failure(bits, state)
    rx, rz = _ring_bits(bits, ring_pairs)
    w_ring = ring_failure_weight(rx, rz, state)
    if state == "Y":
        return {"any": w_ring.any(axis=1), "weighted": block_w,
                "per_ring": w_ring.sum(axis=1) / float(nring),
                "per_ring_weighted": w_ring.sum(axis=1) / float(nring)}
    return {"any": bits.any(axis=1), "weighted": block_w,
            "per_ring": (rx | rz).sum(axis=1) / float(nring),
            "per_ring_weighted": w_ring.sum(axis=1) / float(nring)}


def ring_class_codes_wide(mask: np.ndarray, k: int, ring_pairs) -> np.ndarray:
    """Residual mask -> (n, nring) class codes (0 no error / 1 X̄ / 2 Ȳ / 3 Z̄; as
    acceptance_curve.ring_class_codes)."""
    x, z = _ring_bits(unpack_mask(mask, k), ring_pairs)
    return np.where(z & ~x, 1, np.where(x & z, 2, np.where(x, 3, 0))).astype(np.uint8)


# =====================================================================================
# Summarize (structure as in acceptance_curve.summarize; k, the ring count, and the ring labels are passed in
# by the caller from the manifest)
# =====================================================================================
def _count_entry(e: float, n: int) -> dict:
    return {"fail_count": e, "err": e / max(1, n), "err_ci95": list(wilson_interval(e, int(n)))}


def summarize_wide(first_layer: np.ndarray, data: dict, windows: list[int], targets: list[float], rounds: int,
                   k: int, ring_pairs, ring_labels, confidences=CONFIDENCES, state: str = "T") -> dict:
    """windows[W] = {hard_keep, hard_retention, any, weighted, per_ring, per_ring_weighted, per_ring_counts}.

    Non-full-hard-postselection windows: metric in {any, weighted} = {no_gap_filter, raw_undecoded_err,
    <conf>: {targets, _curve}}; the per-state metrics per_ring / per_ring_weighted = {selection: "any",
    no_gap_filter, raw_undecoded_err, <conf>: {targets, _curve}} (working points and the curve tau grid are set
    by any); per_ring_counts as in acceptance_curve.summarize. _curve is dropped by write_summary after the csv
    is written. Full-hard-postselection windows: every metric = {fail_count, err, err_ci95} (raw obs).
    state: the failure weights (failure_metrics_wide; the weighting and the documentation of the per-ring
    counts switch tables accordingly); the default "T" is bitwise unchanged.
    rounds: W >= rounds + 1 counts as full hard postselection (route 1 = R; route 2 Y passes rounds13 + 2 =
    last layer - 1 from the caller).
    """
    N = len(first_layer)
    out = {"N": int(N), "windows": {}}
    fm = failure_metrics_wide(data["resid"], k, ring_pairs, state)
    fm_raw = failure_metrics_wide(data["raw_obs"], k, ring_pairs, state)
    codes = ring_class_codes_wide(data["resid"], k, ring_pairs)
    codes_raw = ring_class_codes_wide(data["raw_obs"], k, ring_pairs)
    labels = list(ring_labels)
    rc_head = {"ring_order": labels, "classes": dict(RING_CLASS_DOCS[state])}
    rp_kw = {} if state == "T" else {"state": state}       # for T the ring_point call is verbatim as before
    confidences = tuple(c for c in confidences if c in data)

    def block_extra(fmx, sel, nk, **kw):
        return dict(kw, fail_any_count=float(fmx["any"][sel].sum()), fail_any_err=float(fmx["any"][sel].sum()) / max(1, nk),
                    block_weighted_count=float(fmx["weighted"][sel].sum()),
                    block_weighted_err=float(fmx["weighted"][sel].sum()) / max(1, nk))

    for W in windows:
        hard = first_layer > W
        nh = int(hard.sum())
        row = {"hard_keep": nh, "hard_retention": float(hard.mean())}
        if W >= rounds + 1:
            for m in CURVE_METRICS:
                row[m] = _count_entry(float(fm_raw[m][hard].sum()), nh)
            row["decoded_equals_raw"] = bool(np.array_equal(data["resid"][hard], data["raw_obs"][hard]))
            cnt = ring_counts_top(ring_events(hard, np.zeros(N), codes_raw), nh)
            row["per_ring_counts"] = {**rc_head, "point": ring_point(
                cnt, nh, labels, **rp_kw, **block_extra(fm_raw, hard, nh, retention=float(hard.mean())))}
            out["windows"][str(W)] = row
            continue
        if not data["decoded"][hard].all():
            raise ValueError(f"the W={W} hard-postselected samples are not all decoded (needs min_layer <= {W})")
        for name in ("any", "weighted"):
            row[name] = {"no_gap_filter": _count_entry(float(fm[name][hard].sum()), nh),
                         "raw_undecoded_err": float(fm_raw[name][hard].mean()) if nh else None}
            for conf in confidences:
                cur = sweep(N, hard, data[conf], fm[name])
                row[name][conf] = {"targets": {f"{t:.0e}": {"point": max_retention_at(cur, t),
                                                            "wilson_upper": max_retention_at(cur, t, conservative=True)}
                                               for t in targets},
                                   "_curve": cur}
        for m in PER_STATE_METRICS:
            pr = {"selection": "any", "no_gap_filter": _count_entry(float(fm[m][hard].sum()), nh),
                  "raw_undecoded_err": float(fm_raw[m][hard].mean()) if nh else None}
            for conf in confidences:
                cur_any = row["any"][conf]["_curve"]
                cum = sorted_cumsum(hard, data[conf], fm[m])
                pr[conf] = {"targets": {f"{t:.0e}": {"point": per_ring_at(cur_any, cum, t),
                                                     "wilson_upper": per_ring_at(cur_any, cum, t, conservative=True)}
                                        for t in targets},
                            "_curve": per_state_curve(cur_any, cum)}
            row[m] = pr
        ev0 = ring_events(hard, np.zeros(N), codes)
        rc = {**rc_head, "selection": "any",
              "no_gap_filter": ring_point(ring_counts_top(ev0, nh), nh, labels, **rp_kw,
                                          **block_extra(fm, hard, nh, retention=float(hard.mean())))}
        for conf in confidences:
            cur_any, cur_w = row["any"][conf]["_curve"], row["weighted"][conf]["_curve"]
            ev = ring_events(hard, data[conf], codes)
            tg = {}
            for t in targets:
                entry = {}
                for key, cons in (("point", False), ("wilson_upper", True)):
                    j = _select_index(cur_any, t, conservative=cons)
                    if j is None:
                        entry[key] = None
                        continue
                    nk = int(cur_any["n_keep"][j])
                    entry[key] = ring_point(ring_counts_top(ev, nk), nk, labels, **rp_kw,
                                            tau=float(cur_any["tau"][j]), retention=float(cur_any["retention"][j]),
                                            fail_any_count=float(cur_any["fail_count"][j]),
                                            fail_any_err=float(cur_any["err"][j]),
                                            block_weighted_count=float(cur_w["fail_count"][j]),
                                            block_weighted_err=float(cur_w["err"][j]))
                tg[f"{t:.0e}"] = entry
            rc[conf] = {"targets": tg}
        row["per_ring_counts"] = rc
        out["windows"][str(W)] = row
    return out


# =====================================================================================
# Run-directory reading and writing
# =====================================================================================
def chunk_files(run_dir: Path) -> list[Path]:
    """The persisted chunks (excluding half-written .tmp.npz)."""
    return sorted(f for f in (Path(run_dir) / "chunks").glob("chunk_*.npz") if not f.name.endswith(".tmp.npz"))


def load_chunks(run_dir: Path) -> tuple[dict, list[int]]:
    """All chunks concatenated along axis 0."""
    files = chunk_files(run_dir)
    if not files:
        raise FileNotFoundError(f"{run_dir} has no chunks")
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, [int(f.stem.split("_")[1]) for f in files]


def windows_for(rounds: int, min_layer: int) -> list[int]:
    """Settleable windows: min_layer..R (decoding needed) + R+1 (full hard postselection)."""
    return list(range(min_layer, rounds + 1)) + [rounds + 1]


def timing_files(run_dir: Path) -> list[Path]:
    """Timing files: a single-machine batch = run_dir/timing.jsonl; a --merge merged directory additionally has
    shards/shard<K>of<N>.timing.jsonl (one per shard), all aggregated."""
    run_dir = Path(run_dir)
    files = [run_dir / "timing.jsonl"] if (run_dir / "timing.jsonl").exists() else []
    if (run_dir / "shards").is_dir():
        files += sorted((run_dir / "shards").glob("*.timing.jsonl"))
    return files


def timing_stats(run_dir: Path) -> dict | None:
    """timing.jsonl (one row per chunk from run_formal: n, wall_s, cpu_s, cache-count deltas) -> CPU seconds and
    wall-clock seconds per sampled shot, plus cache-hit statistics.
    row_*: the fast-backend whole-row cache (counted per unique syndrome within a chunk); sector_*: the sector
    BP-OSD subproblem cache (counted per subproblem).
    A merged directory (with shards/) additionally aggregates the shards' timings (timing_files) and records
    timing_sources; a single-machine batch reads only timing.jsonl and its output is unchanged."""
    files = timing_files(run_dir)
    if not files:
        return None
    rows = {}
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["chunk"]] = r          # a recomputed chunk (resume overwriting .tmp) keeps only the last row
    n = sum(r["n"] for r in rows.values())
    if n == 0:
        return None
    cpu = sum(r["cpu_s"] for r in rows.values())
    wall = sum(r["wall_s"] for r in rows.values())
    out = {"chunks": len(rows), "shots": n, "cpu_s_total": cpu, "cpu_s_per_shot": cpu / n,
           "worker_wall_s_per_shot": wall / n}
    # cache hits (run_formal records per-chunk deltas; a timing.jsonl without these keys reports nothing)
    if all("sector_hits" in r for r in rows.values()):
        tot = {k: sum(int(r.get(k, 0)) for r in rows.values())
               for k in ("decoded", "unique", "row_hits", "row_misses", "sector_hits", "sector_misses")}
        rq, sq = tot["row_hits"] + tot["row_misses"], tot["sector_hits"] + tot["sector_misses"]
        out["cache"] = {**tot,
                        "row_hit_rate_unique": tot["row_hits"] / rq if rq else None,        # per unique syndrome in the chunk
                        "row_decoded_per_decoded_shot": tot["row_misses"] / tot["decoded"] if tot["decoded"] else None,
                        "sector_hit_rate": tot["sector_hits"] / sq if sq else None}
    if (Path(run_dir) / "shards").is_dir():
        out["timing_sources"] = [f.relative_to(run_dir).as_posix() for f in files]
    return out


def write_summary(run_dir: Path, extra: dict | None = None) -> dict:
    """Reads manifest + chunks -> summary.json, curves.csv (+ acceptance_curve.png); returns the summary dict.
    Route 2 (manifest params.route == 2) dispatches to write_summary_route2. extra (missing index ranges when
    --merge found shards missing) is merged into the top level of the summary; the default None keeps the output
    bitwise as before."""
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    # state: a manifest without the key counts as T
    state = man["params"].get("state", "T")
    if state not in STATES:
        raise ValueError(f"manifest state {state!r} is invalid")
    route = int(man["params"]["route"])
    if route == 2 and state == "T":
        return write_summary_route2(run_dir, man, extra)
    P, circ = man["params"], man["circuit"]
    data, ids = load_chunks(run_dir)
    k = int(circ["num_observables"])
    n_chunks = -(-P["shots"] // P["chunk"])
    # route 2 Y (run/route2_stim.py chunks are in the route-1 format): layer numbers = 1 first-layer anchor,
    # 2 check, 3 interface anchor, 4.. differential, last layer rounds13 + 3
    r_eff = int(P["rounds"]) + (2 if route == 2 else 0)
    if "fail_rings" in data:          # route-2 Y chunks additionally store the per-ring failure bits: reconciled shot by shot with the w_r recomputed from resid via ring_pairs
        res, dec0 = data["resid"].astype(np.uint64), data["decoded"].astype(bool)
        w = np.zeros(len(res), np.uint64)
        for r, (a, b) in enumerate(circ["ring_pairs"]):
            w |= (((res >> np.uint64(a)) ^ (res >> np.uint64(b))) & np.uint64(1)) << np.uint64(r)
        w[~dec0] = 0
        if not (np.array_equal(w, data["fail_rings"].astype(np.uint64)) and np.array_equal(w != 0, data["fail"])):
            raise ValueError("the chunk's fail_rings / fail does not match the Y failure bits recomputed from resid via ring_pairs")
    s = summarize_wide(data["first_layer"], data, windows_for(r_eff, P["min_layer"]), TARGETS, r_eff,
                       k, circ["ring_pairs"], circ["ring_labels"], state=state)
    s.update(route=P["route"], state=state, l=P["l"], code=circ["code"], num_observables=k,
             num_rings=len(circ["ring_pairs"]), chunks_done=len(ids), chunks_total=n_chunks, partial=len(ids) < n_chunks)
    if state == "Y":
        s.update(p_init=P["p_init"], p_init_status=P.get("p_init_status"),
                 failure_rule="Y: per-ring w_r = (Xbar-type bit) xor (Zbar-type bit); Xbar/Zbar residual -> 1; Ybar -> 0; any = any ring with w_r = 1")
        if route == 2:
            s.update(check=circ.get("check"), relay_params_status=P.get("relay_params_status"),
                     aug_c_status=P.get("aug_c_status"))
        warn = []
        if str(P.get("p_init_status", "")).startswith("placeholder"):
            warn.append(f"p_init = {P['p_init']} is a placeholder ({P.get('p_init_status')})")
        if str(P.get("relay_params_status", "")).startswith("untuned"):
            warn.append(f"Relay parameters are untuned placeholders ({P.get('relay_params_status')}); c = 2.4 uncalibrated")
        if warn:
            s = {"WARNING": "; ".join(warn) + "; must be replaced before production mining (switching/RUN.md)", **s}
    dec = data["decoded"]
    s["decoded_fraction"] = float(dec.mean())
    s["decode_ok_fraction"] = float(data["decode_ok"][dec].mean()) if dec.any() else None
    s["relay_converged_fraction"] = float(data["converged"][dec].mean()) if dec.any() else None
    s["timing"] = timing_stats(run_dir)

    rows = []
    for W, row in s["windows"].items():
        for name in CURVE_METRICS:
            for conf in CONFIDENCES:
                node = row.get(name, {}).get(conf)
                cur = node.pop("_curve", None) if isinstance(node, dict) else None
                if cur is None or len(cur["tau"]) == 0:
                    continue
                # curve to csv: threshold points thinned in order to <= 400 points, keeping all fail_count
                # change points as well
                n_pts = len(cur["tau"])
                change = np.flatnonzero(np.r_[True, np.diff(cur["fail_count"]) != 0])
                keep_idx = np.unique(np.r_[np.linspace(0, n_pts - 1, 400).astype(int), change, change - 1].clip(0))
                for j in keep_idx:
                    rows.append((W, name, conf, cur["tau"][j], cur["n_keep"][j], cur["retention"][j],
                                 cur["fail_count"][j], cur["err"][j], cur["err_lo"][j], cur["err_hi"][j]))
    with open(run_dir / "curves.csv", "w", encoding="utf-8", newline="\n") as f:   # LF even on Windows (byte-identical artifacts across platforms)
        f.write("W,metric,confidence,tau,n_keep,total_retention,fail_count,err,err_lo95,err_hi95\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    if extra:
        s.update(extra)
    (run_dir / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8",
                                          newline="\n")
    _plot(run_dir, rows, s)
    return s


# =====================================================================================
# Route 2 (magna exact conditional failure probabilities; the chunk format of run/route2_magna.py)
# =====================================================================================
def sweep_prob(n_total: int, keep_hard: np.ndarray, conf: np.ndarray, fail_prob: np.ndarray) -> dict:
    """The full-threshold sweep for route 2: fail_prob in [0, 1] is the per-shot exact conditional failure
    probability (the magna error, method A*). Sorting and thresholds as in acceptance_curve.sweep (confidence
    descending, stable, non-finite -> -inf; tau = every distinct value, keep <=> conf >= tau).
    Returns sweep's keys (fail_count = the probability sum; err = the mean; err_lo/err_hi = the Wilson 95%
    obtained by plugging in (fail_count, n_keep), conservative for [0,1]-valued quantities: Var <= mu(1-mu))
    plus err_se = the sample standard error sqrt((Σf²/n - err²)/n)."""
    c = np.asarray(conf, dtype=np.float64)[keep_hard]
    f = np.asarray(fail_prob, dtype=np.float64)[keep_hard]
    keys = ("tau", "n_keep", "retention", "fail_count", "err", "err_lo", "err_hi", "err_se")
    if c.size == 0:
        return {k: np.array([], int if k == "n_keep" else float) for k in keys}
    c = np.where(np.isfinite(c), c, -np.inf)
    order = np.argsort(-c, kind="stable")
    c, f = c[order], f[order]
    last = np.flatnonzero(np.r_[c[1:] != c[:-1], True])
    n_keep = last + 1
    s1, s2 = np.cumsum(f)[last], np.cumsum(f * f)[last]
    err = s1 / n_keep
    se = np.sqrt(np.maximum(0.0, s2 / n_keep - err * err) / n_keep)
    lo, hi = wilson_interval_vec(s1, n_keep)
    idx = np.argsort(c[last])
    return {"tau": c[last][idx], "n_keep": n_keep[idx], "retention": n_keep[idx] / n_total, "fail_count": s1[idx],
            "err": err[idx], "err_lo": lo[idx], "err_hi": hi[idx], "err_se": se[idx]}


def _prob_entry(f: np.ndarray, n_total: int) -> dict:
    n = len(f)
    if n == 0:
        return {"n_keep": 0, "retention": 0.0, "fail_count": 0.0, "err": None, "err_se": None, "err_ci95": None}
    m = float(f.mean())
    return {"n_keep": n, "retention": n / n_total, "fail_count": float(f.sum()), "err": m,
            "err_se": float(np.sqrt(max(0.0, float((f * f).mean()) - m * m) / n)),
            "err_ci95": list(wilson_interval(float(f.sum()), n))}


def _point_with_se(curve: dict, target: float, conservative: bool) -> dict | None:
    j = _select_index(curve, target, conservative=conservative)
    if j is None:
        return None
    nk, nt = float(curve["n_keep"][j]), float(curve["n_keep"][j]) / float(curve["retention"][j])
    pt = {k: float(v[j]) for k, v in curve.items()}
    pt["retention_se"] = float(np.sqrt(pt["retention"] * (1 - pt["retention"]) / nt))
    pt["n_keep"] = int(nk)
    return pt


def _per_ring_point(cur_block: dict, cur_pr: dict, target: float, conservative: bool, conf: np.ndarray,
                    acc: np.ndarray, rings: np.ndarray) -> dict | None:
    """The per-ring working point for route 2 T: tau is chosen by the block-level fail_prob curve (cur_block) at
    target (as _point_with_se), and the value is read on the same tau from the per_ring curve (cur_pr, sharing
    cur_block's tau grid); rings = the per-ring means of fail_prob_rings over the kept set at that tau."""
    j = _select_index(cur_block, target, conservative=conservative)
    if j is None:
        return None
    nk = int(cur_pr["n_keep"][j])
    nt = nk / float(cur_pr["retention"][j])
    pt = {k: float(v[j]) for k, v in cur_pr.items()}
    pt["retention_se"] = float(np.sqrt(pt["retention"] * (1 - pt["retention"]) / nt))
    pt["n_keep"] = nk
    c = np.asarray(conf, dtype=np.float64)
    keep = acc & (np.where(np.isfinite(c), c, -np.inf) >= cur_pr["tau"][j])
    if int(keep.sum()) != nk:
        raise AssertionError("the per-ring working point's kept count does not match the curve")
    pt["rings"] = rings[keep].mean(axis=0).tolist()
    pt["block_fail_prob_err"] = float(cur_block["err"][j])
    return pt


def write_summary_route2(run_dir: Path, man: dict, extra: dict | None = None) -> dict:
    """Route 2: hard postselection (layer <= 3) acceptance bit + g_eff / g_eff_aug threshold tau sweep -> total
    retention and conditional failure rate (the mean of the per-shot exact conditional failure probabilities from
    magna) with standard errors. relay_params_status is written at the top of summary.json (a status starting with
    "untuned" adds a WARNING)."""
    P, circ = man["params"], man["circuit"]
    data, ids = load_chunks(run_dir)
    N = len(data["accepted"])
    n_chunks = -(-P["shots"] // P["chunk"])
    acc = data["accepted"].astype(bool)
    if not np.array_equal(acc, data["first_layer"] > int(P["min_layer"])):
        raise ValueError("the chunk's accepted does not match first_layer > min_layer")
    if not np.all(data["weight"] == 1.0):
        raise ValueError("route-2 physical sampling weights must be exactly 1 (magna weight_scientific); a non-1 weight appeared, the settlement convention needs revisiting")
    if np.any(data["fail_prob"][~acc] != 0):
        raise ValueError("fail_prob of a rejected shot must be 0")
    f = data["fail_prob"]
    na = int(acc.sum())
    nring = int(circ["num_rings"])
    rings = data.get("fail_prob_rings")
    if rings is not None:
        rings = np.asarray(rings, dtype=np.float64)
        if rings.shape != (N, nring):
            raise ValueError(f"fail_prob_rings shape {rings.shape} != ({N}, {nring})")
        if np.any(rings[~acc] != 0) or np.any((rings < 0) | (rings > 1)):
            raise ValueError("fail_prob_rings must lie in [0, 1] and be 0 for rejected shots")
        tol = 1e-12
        if np.any(f < rings.max(axis=1) - tol) or np.any(f > rings.sum(axis=1) + tol):
            raise ValueError("the block-level fail_prob is incompatible with the per-ring fail_prob_rings (max_r f_r <= fail_prob <= Σ_r f_r required)")
        pr = rings.mean(axis=1)
    W = str(int(P["min_layer"]))
    row = {"hard_keep": na, "hard_retention": na / N if N else 0.0,
           "hard_retention_se": float(np.sqrt(na / N * (1 - na / N) / N)) if N else None}
    node = {"no_gap_filter": _prob_entry(f[acc], N)}
    curves = {}
    for conf in CONFIDENCES:
        cur = sweep_prob(N, acc, data[conf], f)
        curves[conf] = cur
        node[conf] = {"targets": {f"{t:.0e}": {"point": _point_with_se(cur, t, False),
                                                "wilson_upper": _point_with_se(cur, t, True)} for t in TARGETS}}
    row["fail_prob"] = node
    pr_curves = {}
    if rings is None:
        row["per_ring_weighted"] = None
    else:
        prn = {"selection": "fail_prob",
               "no_gap_filter": {**_prob_entry(pr[acc], N), "rings": rings[acc].mean(axis=0).tolist() if na else None}}
        for conf in CONFIDENCES:
            cur_pr = sweep_prob(N, acc, data[conf], pr)
            if not np.array_equal(cur_pr["tau"], curves[conf]["tau"]):
                raise AssertionError("the per_ring and fail_prob tau grids differ")
            pr_curves[conf] = cur_pr
            prn[conf] = {"targets": {f"{t:.0e}": {key: _per_ring_point(curves[conf], cur_pr, t, cons, data[conf], acc, rings)
                                                   for key, cons in (("point", False), ("wilson_upper", True))}
                                     for t in TARGETS}}
        row["per_ring_weighted"] = prn
    untuned = str(P.get("relay_params_status", "")).startswith("untuned")
    s = {"WARNING": ("Relay parameters are untuned placeholders (" + str(P.get("relay_params_status")) + "); c = 2.4 uncalibrated; "
                     "must be replaced with tuned results before production mining (switching/RUN.md route-2 section)") if untuned else None,
         "relay_params_status": P.get("relay_params_status"), "aug_c_status": P.get("aug_c_status"),
         "N": int(N), "windows": {W: row}, "route": 2, "state": "T", "l": P["l"], "code": circ["code"], "check": circ["check"],
         "num_observables": int(circ["num_observables"]), "num_rings": int(circ["num_rings"]),
         "chunks_done": len(ids), "chunks_total": n_chunks, "partial": len(ids) < n_chunks,
         "semantics": "fail_prob = magna per-shot exact conditional failure probability (any of the 2l rings fails = block-level 1 - F; task does not sample the final T-basis readout); "
                      "per_ring_weighted = per-ring exact conditional 1 - F_r (fail_prob_rings; magna moments for the same shot) averaged over the 2l rings; "
                      "working point selected by fail_prob and read at the same tau; rings = each ring's own value (null for batches without fail_prob_rings); "
                      "err = mean fail_prob on the accepted set; err_se = sample standard error; err_ci95 / err_lo95 / err_hi95 = "
                      "Wilson 95% from sum(fail_prob) and n (conservative); total_retention = hard postselection (layer <=3) x soft-filter acceptance"}
    s["decoded_fraction"] = float(data["decoded"].mean()) if N else None
    s["decode_ok_fraction"] = float(data["decode_ok"][acc].mean()) if na else None
    s["relay_converged_fraction"] = float(data["converged"][acc].mean()) if na else None
    s["weights_all_one"] = True
    tm = timing_stats(run_dir)
    if tm is not None and na:
        rc, sc = data["relay_cpu_s"][acc].astype(np.float64), data["soft_cpu_s"][acc].astype(np.float64)
        tm["decode_cpu_s_per_accepted"] = {"relay_mean": float(np.nanmean(rc)), "soft_mean": float(np.nanmean(sc)),
                                           "relay_p95": float(np.nanpercentile(rc, 95)),
                                           "soft_p95": float(np.nanpercentile(sc, 95))}
    s["timing"] = tm
    rows = []
    for conf, cur in curves.items():
        n_pts = len(cur["tau"])
        if n_pts == 0:
            continue
        keep_idx = np.unique(np.r_[np.linspace(0, n_pts - 1, 400).astype(int)])
        for metric, cc in (("fail_prob", cur), ("per_ring_weighted", pr_curves.get(conf))):
            if cc is None:
                continue
            for j in keep_idx:
                rows.append((W, metric, conf, cc["tau"][j], cc["n_keep"][j], cc["retention"][j],
                             cc["fail_count"][j], cc["err"][j], cc["err_lo"][j], cc["err_hi"][j], cc["err_se"][j]))
    with open(run_dir / "curves.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("W,metric,confidence,tau,n_keep,total_retention,fail_count,err,err_lo95,err_hi95,err_se\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    if extra:
        s.update(extra)
    (run_dir / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8",
                                          newline="\n")
    _plot_route2(run_dir, rows, s)
    return s


def _plot_route2(run_dir: Path, rows: list, s: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    W0 = list(s["windows"])[0]
    for conf, ls in (("g_eff", "--"), ("g_eff_aug", "-")):
        pts = [(r[5], r[7]) for r in rows if r[2] == conf and r[7] > 0]
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, ls=ls, label=f"W={W0} + {conf} filter")
    for W, row in s["windows"].items():
        e = row["fail_prob"]["no_gap_filter"]["err"]
        if e:
            ax.plot([row["hard_retention"]], [e], "k*", ms=10, label=f"W={W} hard postselection only")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total retention (hard keep x gap accept)")
    ax.set_ylabel("conditional failure probability (magna exact, any ring)")
    title = f"route 2 {s['code']} ({s['check']}), N={s['N']}" + (" (partial)" if s["partial"] else "")
    if s.get("WARNING"):
        title += "\nUNTUNED Relay placeholder parameters"
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    if ax.get_legend_handles_labels()[0]:          # a small batch may have no shot with failure probability > 0 (no points on the log axis)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "acceptance_curve.png", dpi=150)
    plt.close(fig)


def _plot(run_dir: Path, rows: list, s: dict) -> None:
    """Retention-vs-block-error-rate curves (the "any" convention; optional, skipped when matplotlib is
    missing)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ci, W in enumerate(s["windows"]):
        for conf, ls in (("g_eff", "--"), ("g_eff_aug", "-")):
            pts = [(r[5], r[7]) for r in rows if r[0] == W and r[1] == "any" and r[2] == conf and r[7] > 0]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=colors[ci % len(colors)], ls=ls, label=f"W={W} + {conf} filter")
    for W, row in s["windows"].items():
        if "decoded_equals_raw" in row:
            ax.plot([row["hard_retention"]], [max(row["any"]["err"], 1e-9)], "k*", ms=10,
                    label=f"W={W} full hard postselection")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total retention (hard keep x gap accept)")
    ax.set_ylabel(f"conditional logical error (any of {s['num_observables']} obs)" if s.get("state", "T") == "T" else
                  "conditional |Y> failure (any ring x xor z)")
    ax.set_title(f"route {s['route']} {s.get('state', 'T')} {s['code']}, N={s['N']}" + (" (partial)" if s["partial"] else "")
                 + ("\nPLACEHOLDER parameters (see WARNING)" if s.get("WARNING") else ""))
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "acceptance_curve.png", dpi=150)
    plt.close(fig)


def utf8_stdio() -> None:
    """For the CLI entry point: reconfigure stdout/stderr to UTF-8 (when Windows redirects to a file the default
    is the ANSI code page, and printing non-ANSI characters such as those in manifest values raises
    UnicodeEncodeError). A no-op on Linux, which is already UTF-8."""
    for s in (sys.stdout, sys.stderr):
        if (getattr(s, "encoding", "") or "").lower().replace("-", "") != "utf8" and hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    args = ap.parse_args()
    s = write_summary(Path(args.run_dir))
    print(json.dumps({W: {"hard_retention": r["hard_retention"]} for W, r in s["windows"].items()}
                     | {"partial": s["partial"], "timing": s["timing"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    utf8_stdio()
    sys.exit(main())
