# -*- coding: utf-8 -*-
"""Settlement of wave-file merge directories: reads ``waves/*/wave_reduced.npz`` and
writes ``summary.json`` / ``curves.csv`` structured like ``switching/run/settle.py:write_summary_route2``.

Entry point ``write_summary(rollup_dir) -> dict`` (called by ``campaign.rollup.merge_reduced``; the returned
``N`` must equal the total merged shots).

Relation to per-shot settlement (settle) (cross-checked in campaign/tests/test_settle_hist.py):

- the tau grid = counting-histogram bin edges (1/64; the HIST_* of ``config.driver``): for each
  non-empty bin k take its lower edge (bin 0 = -inf, bin 9217 = 96). settle's tau grid is every
  distinct confidence value; the retained sets correspond via "settle's tau_j falls in bin k and is
  the minimum inside bin k". This module only emits points at bin edges; the summary records ``tau_grid = "bin edges 1/64"``.
- ``n_keep`` / ``retention``: given by suffix sums of the merged counting histograms, exact.
- ``fail_count`` / ``err`` / ``err_se`` / ``err_lo`` / ``err_hi``: lay each wave's rows (accepted shots with
  fail_prob != 0 or some ring != 0) in global shot order (wave seed ascending, rows_chunk, rows_index),
  then stable-sort by -conf and cumsum. settle's cumsum only has extra fail_prob=0 terms; adding
  0.0 leaves floats unchanged, so the values equal settle bitwise on the same retained set (same formula/dtype/op order as ``settle.sweep_prob``).
- exceptions (rtol ~1e-12, not bitwise): the ``no_gap_filter`` err / fail_count / err_se (settle
  uses ``f.mean()`` / ``f.sum()``; numpy pairwise summation depends on the position of the zero terms,
  this module uses a sequential sum) and the per-ring working point ``rings`` / ``per_ring_weighted.no_gap_filter.rings``
  (settle takes ``mean(axis=0)`` over the whole retained set; this module sums the nonzero rows and divides by n_keep).
- per-shot quantities absent from wave files: ``decode_ok_fraction`` and ``relay_converged_fraction``
  are None (rows only hold shots with a failure probability); ``timing`` is None (a merge directory has
  no timing.jsonl). ``decoded_fraction`` = n_accepted / N (GPU bench decoded == accepted), exact.

settle and acceptance_curve are referenced read-only (``campaign.common.settle_shared()``, i.e.
``run.settle`` / ``acceptance_curve`` over ``_paths.ensure_deps()``); the formula functions (``_point_with_se``,
``wilson_interval_vec``, ``wilson_interval``, ``_select_index``, TARGETS, CONFIDENCES, ``_plot_route2``) are always imported, never copied.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from route2production_gpu.campaign import common
from route2production_gpu.config import campaign as CC
from route2production_gpu.config import defaults as D

__all__ = ["TAU_GRID_NOTE", "load_rollup", "hist_sweep", "bin_lower_edges", "per_ring_point_hist",
           "write_summary"]

#: tau grid note recorded in summary.json (wording kept from the brief)
TAU_GRID_NOTE = "bin edges 1/64"

_CURVE_KEYS = ("tau", "n_keep", "retention", "fail_count", "err", "err_lo", "err_hi", "err_se")


class SettleHistError(ValueError):
    """Wave-file contents incompatible with the settlement conventions (fail loudly, write no summary)."""


# =====================================================================================
# Loading
# =====================================================================================
def _wave_dirs(rollup_dir: Path, man: dict) -> list[Path]:
    """Wave-file directories sorted by ascending seed (= the order of rollup manifest campaign.waves)."""
    waves = (man.get("campaign") or {}).get("waves")
    if waves:
        ordered = sorted(waves, key=lambda e: int(e["seed"]))
        return [rollup_dir / "waves" / str(e["tag"]) for e in ordered]
    found = []
    for p in sorted((rollup_dir / "waves").glob(f"*/{CC.WAVE_REDUCED_NAME}")):
        wm = json.loads((p.parent / "manifest.json").read_text(encoding="utf-8"))
        found.append((int(wm["params"]["seed"]), p.parent))
    if not found:
        raise SettleHistError(f"{rollup_dir}: no waves/*/{CC.WAVE_REDUCED_NAME} found at all")
    seeds = [s for s, _ in found]
    if len(set(seeds)) != len(seeds):
        raise SettleHistError(f"{rollup_dir}: duplicate wave-file seed {seeds}")
    return [d for _, d in sorted(found)]


def load_rollup(rollup_dir: Path) -> dict:
    """-> {man, N, n_accepted, chunks_done, chunks_total, hist{conf}, rows{field}}.

    rows are laid out in global shot order (wave seed ascending -> rows_chunk -> rows_index); hist is the per-wave bin-wise sum (uint64 -> int64)."""
    rollup_dir = Path(rollup_dir)
    man = json.loads((rollup_dir / "manifest.json").read_text(encoding="utf-8"))
    P = man["params"]
    min_layer = int(P["min_layer"])
    dirs = _wave_dirs(rollup_dir, man)
    N = n_acc = chunks_done = chunks_total = n_cap = 0
    hist = {"g_eff": np.zeros(D.HIST_NBINS, np.int64), "g_eff_aug": np.zeros(D.HIST_NBINS, np.int64)}
    parts: list[dict] = []
    for d in dirs:
        wm = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        wp = wm["params"]
        info, problems = common.check_wave_reduced(d / CC.WAVE_REDUCED_NAME, shots=int(wp["shots"]),
                                                   chunk=int(wp["chunk"]), min_layer=min_layer)
        if problems:
            raise SettleHistError(f"{d}: wave-file self-check failed: " + ";".join(problems))
        with np.load(d / CC.WAVE_REDUCED_NAME, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        N += int(a["n_shots"])
        n_acc += int(a["n_accepted"])
        n_cap += int(a["n_cap_hit"])                     # per-wave cap-hit shots (already checked by check_wave_reduced)
        chunks_done += int(a["chunk_ids"].size)
        chunks_total += common.expected_n_chunks(int(wp["shots"]), int(wp["chunk"]))
        for conf in hist:
            h = np.asarray(a[f"hist_{conf}"])
            if h.shape != (D.HIST_NBINS,):
                raise SettleHistError(f"{d}: hist_{conf} shape {h.shape} != ({D.HIST_NBINS},)")
            hist[conf] += h.astype(np.int64)
        rc, ri = np.asarray(a["rows_chunk"], np.int64), np.asarray(a["rows_index"], np.int64)
        order = np.lexsort((ri, rc))                     # in-wave global order (the write order already is; sorted again to be safe)
        parts.append({k[5:]: np.asarray(v)[order] for k, v in a.items() if k.startswith("rows_")})
    rows = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    if N != int(P["shots"]):
        raise SettleHistError(f"wave-file n_shots total {N} != rollup manifest params.shots {P['shots']}")
    return {"man": man, "N": N, "n_accepted": n_acc, "chunks_done": chunks_done,
            "chunks_total": chunks_total, "n_cap_hit_total": n_cap, "hist": hist, "rows": rows, "min_layer": min_layer}


def _check_rows(rows: dict, hist: dict, nring: int, min_layer: int) -> np.ndarray:
    """rows settlement assertions (the same three as settle.py write_summary_route2 + histogram consistency); returns rings (float64)."""
    from route2production_gpu.seam.bench_store import hist_bins  # noqa: PLC0415
    acc = np.asarray(rows["accepted"], bool)
    if not acc.all():
        raise SettleHistError("rows contain an unaccepted shot")
    if not np.all(np.asarray(rows["first_layer"]) > min_layer):
        raise SettleHistError(f"rows first_layer must all be > {min_layer}")
    if not np.all(np.asarray(rows["weight"]) == 1.0):
        raise SettleHistError("route 2 physical sampling weights must be 1; rows contain a non-1 weight")
    f = np.asarray(rows["fail_prob"], np.float64)
    rings = np.asarray(rows["fail_prob_rings"], np.float64)
    if rings.shape != (f.size, nring):
        raise SettleHistError(f"rows_fail_prob_rings shape {rings.shape} != ({f.size}, {nring})")
    if np.any((rings < 0) | (rings > 1)) or np.any((f < 0) | (f > 1)):
        raise SettleHistError("fail_prob / fail_prob_rings must lie in [0, 1]")
    tol = 1e-12
    if f.size and (np.any(f < rings.max(axis=1) - tol) or np.any(f > rings.sum(axis=1) + tol)):
        raise SettleHistError("block-level fail_prob incompatible with fail_prob_rings (expected max_r f_r <= fail_prob <= sum_r f_r)")
    for conf, h in hist.items():
        cnt = np.bincount(hist_bins(rows[conf]), minlength=D.HIST_NBINS)
        if np.any(cnt > h):
            raise SettleHistError(f"rows {conf} binned count exceeds the histogram (rows and hist_{conf} inconsistent)")
    return rings


# =====================================================================================
# Curves
# =====================================================================================
def bin_lower_edges() -> np.ndarray:
    """Lower edge of each bin (float64): bin 0 = -inf, bin k in 1..N-2 = LO+(k-1)*STEP, bin N-1 = HI (exact in float64)."""
    nb = int(D.HIST_NBINS)
    e = float(D.HIST_LO) + (np.arange(nb, dtype=np.float64) - 1.0) * float(D.HIST_STEP)
    e[0] = -np.inf
    e[nb - 1] = float(D.HIST_HI)
    return e


def hist_sweep(n_total: int, hist: np.ndarray, conf_rows: np.ndarray, f_rows: np.ndarray, *, ac) -> dict:
    """Full threshold sweep on the bin-edge tau grid (keys as in settle.sweep_prob, tau ascending).

    hist = the merged counting histogram of accepted shots; conf_rows / f_rows = the rows' confidences and failure probabilities (global shot order).
    n_keep(tau_k) = sum_{k'>=k} hist[k']; fail_count = the cumsum of f over rows stable-sorted by -conf,
    evaluated at "the last row with conf >= tau_k" (0.0 when no such row)."""
    from route2production_gpu.seam.bench_store import hist_bins  # noqa: PLC0415
    h = np.asarray(hist, np.int64)
    nz = np.flatnonzero(h)
    if nz.size == 0:
        return {k: np.array([], int if k == "n_keep" else float) for k in _CURVE_KEYS}
    suffix = np.cumsum(h[::-1])[::-1]
    n_keep = suffix[nz].astype(np.int64)
    c = np.asarray(conf_rows, dtype=np.float64)
    c = np.where(np.isfinite(c), c, -np.inf)
    f = np.asarray(f_rows, dtype=np.float64)
    order = np.argsort(-c, kind="stable")
    f = f[order]
    b = hist_bins(np.asarray(conf_rows)[order])          # non-increasing (bin index monotone in conf)
    if b.size and np.any(np.diff(b) > 0):
        raise SettleHistError("bin indices not monotone after sorting (hist_bins incompatible with the -conf sort)")
    cnt = np.searchsorted(-b, -nz, side="right")         # rows with conf >= the lower edge (bin k)
    cs1 = np.r_[0.0, np.cumsum(f)]
    cs2 = np.r_[0.0, np.cumsum(f * f)]
    s1, s2 = cs1[cnt], cs2[cnt]
    err = s1 / n_keep
    se = np.sqrt(np.maximum(0.0, s2 / n_keep - err * err) / n_keep)
    lo, hi = ac.wilson_interval_vec(s1, n_keep)
    return {"tau": bin_lower_edges()[nz], "n_keep": n_keep, "retention": n_keep / n_total, "fail_count": s1,
            "err": err, "err_lo": lo, "err_hi": hi, "err_se": se}


def per_ring_point_hist(cur_block: dict, cur_pr: dict, target: float, conservative: bool, conf_rows: np.ndarray,
                        rings: np.ndarray, *, ac) -> dict | None:
    """Wave-file version of settle._per_ring_point: tau chosen on the block-level curve, per_ring curve read at the same tau; rings =
    each ring's mean over that tau's retained set (nonzero-row sum / n_keep; differs from settle's mean(axis=0) at rtol ~1e-12)."""
    j = ac._select_index(cur_block, target, conservative=conservative)
    if j is None:
        return None
    nk = int(cur_pr["n_keep"][j])
    nt = nk / float(cur_pr["retention"][j])
    pt = {k: float(v[j]) for k, v in cur_pr.items()}
    pt["retention_se"] = float(np.sqrt(pt["retention"] * (1 - pt["retention"]) / nt))
    pt["n_keep"] = nk
    c = np.asarray(conf_rows, dtype=np.float64)
    keep = np.where(np.isfinite(c), c, -np.inf) >= cur_pr["tau"][j]
    pt["rings"] = (rings[keep].sum(axis=0) / nk).tolist()
    pt["block_fail_prob_err"] = float(cur_block["err"][j])
    return pt


def _prob_entry_rows(f_rows: np.ndarray, n_acc: int, n_total: int, ac) -> dict:
    """Wave-file version of settle._prob_entry (accepted set = n_acc shots; f is 0 outside rows).
    fail_count is the sequential sum (= the curve's tau=-inf point); differs from settle's pairwise sum at rtol ~1e-12."""
    if n_acc == 0:
        return {"n_keep": 0, "retention": 0.0, "fail_count": 0.0, "err": None, "err_se": None, "err_ci95": None}
    f = np.asarray(f_rows, np.float64)
    s1 = float(np.cumsum(f)[-1]) if f.size else 0.0
    s2 = float(np.cumsum(f * f)[-1]) if f.size else 0.0
    m = s1 / n_acc
    return {"n_keep": n_acc, "retention": n_acc / n_total, "fail_count": s1, "err": m,
            "err_se": float(np.sqrt(max(0.0, s2 / n_acc - m * m) / n_acc)),
            "err_ci95": list(ac.wilson_interval(s1, n_acc))}


def curves_for(data: dict) -> tuple[dict, dict, np.ndarray]:
    """-> (block-level curves {conf: curve}, per_ring curves {conf: curve}, rings). Shared by write_summary and the cross-check tests."""
    settle, ac = common.settle_shared()
    man, rows = data["man"], data["rows"]
    nring = int(man["circuit"]["num_rings"])
    rings = _check_rows(rows, data["hist"], nring, data["min_layer"])
    pr = rings.mean(axis=1)
    f = np.asarray(rows["fail_prob"], np.float64)
    curves, pr_curves = {}, {}
    for conf in settle.CONFIDENCES:
        curves[conf] = hist_sweep(data["N"], data["hist"][conf], rows[conf], f, ac=ac)
        pr_curves[conf] = hist_sweep(data["N"], data["hist"][conf], rows[conf], pr, ac=ac)
    return curves, pr_curves, rings


# =====================================================================================
# summary
# =====================================================================================
def write_summary(rollup_dir: Path) -> dict:
    """Read the wave files -> summary.json, curves.csv (+ acceptance_curve.png); returns the summary dict (with N)."""
    rollup_dir = Path(rollup_dir)
    settle, ac = common.settle_shared()
    data = load_rollup(rollup_dir)
    man, rows = data["man"], data["rows"]
    P, circ = man["params"], man["circuit"]
    N, na = data["N"], data["n_accepted"]
    curves, pr_curves, rings = curves_for(data)
    f = np.asarray(rows["fail_prob"], np.float64)
    pr = rings.mean(axis=1)                              # same formula as curves_for (row-wise mean, bitwise as settle)
    W = str(int(P["min_layer"]))
    row = {"hard_keep": na, "hard_retention": na / N if N else 0.0,
           "hard_retention_se": float(np.sqrt(na / N * (1 - na / N) / N)) if N else None}
    node = {"no_gap_filter": _prob_entry_rows(f, na, N, ac)}
    for conf in settle.CONFIDENCES:
        cur = curves[conf]
        node[conf] = {"targets": {f"{t:.0e}": {"point": settle._point_with_se(cur, t, False),
                                                "wilson_upper": settle._point_with_se(cur, t, True)}
                                  for t in settle.TARGETS}}
    row["fail_prob"] = node
    prn = {"selection": "fail_prob",
           "no_gap_filter": {**_prob_entry_rows(pr, na, N, ac),
                             "rings": (rings.sum(axis=0) / na).tolist() if na else None}}
    for conf in settle.CONFIDENCES:
        if not np.array_equal(pr_curves[conf]["tau"], curves[conf]["tau"]):
            raise AssertionError("per_ring and fail_prob have different tau grids")
        prn[conf] = {"targets": {f"{t:.0e}": {key: per_ring_point_hist(curves[conf], pr_curves[conf], t, cons,
                                                                          rows[conf], rings, ac=ac)
                                               for key, cons in (("point", False), ("wilson_upper", True))}
                                 for t in settle.TARGETS}}
    row["per_ring_weighted"] = prn
    untuned = str(P.get("relay_params_status", "")).startswith("untuned")
    camp = man.get("campaign") or {}
    s = {"WARNING": ("Relay parameters are untuned placeholders (" + str(P.get("relay_params_status")) + "), c = 2.4 uncalibrated; "
                     "replace them with tuned values before production mining") if untuned else None,
         "relay_params_status": P.get("relay_params_status"), "aug_c_status": P.get("aug_c_status"),
         "N": int(N), "windows": {W: row}, "route": 2, "state": P.get("state", "T"), "l": P["l"],
         "code": circ["code"], "check": circ["check"],
         "num_observables": int(circ["num_observables"]), "num_rings": int(circ["num_rings"]),
         "chunks_done": data["chunks_done"], "chunks_total": data["chunks_total"],
         "partial": data["chunks_done"] < data["chunks_total"],
         "semantics": "fail_prob = magna's exact per-shot conditional failure probability (any of the 2l rings failing = block-level 1 - F); "
                      "per_ring_weighted = the 2l-ring average of the exact per-ring 1 - F_r; the working point is chosen by fail_prob and read at the same tau; "
                      "err = the mean of fail_prob over the accepted set, err_se = the standard error; err_ci95 / err_lo95 / err_hi95 = "
                      "the Wilson 95% interval with (sum fail_prob, n) plugged in (conservative); total_retention = hard post-selection (layer <= 3) x soft-filter acceptance",
         "tau_grid": TAU_GRID_NOTE,
         "settle_source": "campaign.settle_hist (wave files wave_reduced.npz: counting histograms + rows with failure probabilities)",
         "settle_hist_notes": "tau only takes counting-histogram bin edges (1/64); n_keep/retention exact; curve fail_count/err/err_se/Wilson "
                              "match per-shot settle bitwise on the same retained set; no_gap_filter and the rings means differ from settle at "
                              "rtol 1e-12 (summation order); decode_ok_fraction / relay_converged_fraction are absent from wave files, recorded None; "
                              "timing is None (merge directories carry no timing.jsonl)"}
    s["decoded_fraction"] = na / N if N else None
    s["decode_ok_fraction"] = None
    s["relay_converged_fraction"] = None
    s["weights_all_one"] = True
    s["timing"] = None
    s["n_cap_hit_total"] = data["n_cap_hit_total"]      # sum of per-wave wave-file n_cap_hit
    if camp.get("n_cap_hit_total") is not None and int(camp["n_cap_hit_total"]) != data["n_cap_hit_total"]:
        raise SettleHistError(f"rollup manifest n_cap_hit_total={camp['n_cap_hit_total']} != wave-file total "
                              f"{data['n_cap_hit_total']}")
    rows_csv = []
    for conf, cur in curves.items():
        n_pts = len(cur["tau"])
        if n_pts == 0:
            continue
        keep_idx = np.unique(np.r_[np.linspace(0, n_pts - 1, 400).astype(int)])
        for metric, cc in (("fail_prob", cur), ("per_ring_weighted", pr_curves.get(conf))):
            for j in keep_idx:
                rows_csv.append((W, metric, conf, cc["tau"][j], cc["n_keep"][j], cc["retention"][j],
                                 cc["fail_count"][j], cc["err"][j], cc["err_lo"][j], cc["err_hi"][j],
                                 cc["err_se"][j]))
    with open(rollup_dir / "curves.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("W,metric,confidence,tau,n_keep,total_retention,fail_count,err,err_lo95,err_hi95,err_se\n")
        for r in rows_csv:
            fh.write(",".join(str(x) for x in r) + "\n")
    common.atomic_write_text(rollup_dir / "summary.json",
                             json.dumps(s, ensure_ascii=False, indent=1, default=float))
    settle._plot_route2(rollup_dir, rows_csv, s)
    return s
