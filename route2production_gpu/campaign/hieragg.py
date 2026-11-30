# -*- coding: utf-8 -*-
"""Final-stage hierarchical aggregation: the settle stand-in for campaigns too large to settle in memory (the route-2 campaign has 5x10^10 shots; fully offline, pure CPU).

settle.load_chunks concatenates every chunk along axis 0 in memory (~152 B/shot => 1e9 is ~152GB;
5x10^10 cannot be run that way). This tool rewrites **every** statistic of write_summary_route2
into "per-wave partial aggregation -> level-by-level merging", mathematically strictly
identical to the full concatenation (identities over the reals):

  Let U = all shots, w = the wave partition (U = the disjoint union of the U_w), acc = {accepted}; for any tau:
  keep(tau) = {x : conf(x) >= tau} (conf in {g_eff, g_eff_aug}, non-finite -> -inf). Then
  (H1) N, na, decoded/decode_ok/converged counts = the sum of wave counts (integer addition, exact);
  (H2) n_keep(τ)   = #{x ∈ keep(τ)}           = Σ_w #{x ∈ U_w ∩ keep(τ)}
  (H3) S1(tau) = sum over keep(tau) of f  =  sum_w sum over U_w in keep(tau) of f   (S2(tau)=sum f^2, sum pr, sum pr^2, per-ring sums likewise)
  (H4) err = S1/n, err_se = sqrt(max(0, S2/n - err^2)/n), Wilson(S1, n), retention = n/N,
       retention_se = sqrt(r(1-r)/N) are all deterministic functions of (n, N, S1, S2) => same inputs, same outputs;
  (H5) the tau grid = the union of the deduplicated tau values of all waves; keep(tau) values are
       order-independent (settle's stable sort only orders tied-tau rows; row values depend only on the set), so any merge
       order/partition gives row-wise identical curves;
  (H6) float sums: the hierarchical side uses double-double (Neumaier) compensation => error <= n*2^-106*sum|f|,
       below half an ulp of float64 (i.e. zero error at float64 granularity); settle's full-concatenation side uses
       naive accumulation, error <= (n-1)*2^-53*sum|f|; campaign/tests/test_hieragg.py compares the two on synthetic waves.
  (H7) per-shot quantities (pr = the row mean of fail_prob_rings; timing columns nanmean/nanpercentile 95)
       - pr is per-shot deterministic, so it falls under H3; nanpercentile goes through the pooled exact
       order statistics (common.pooled_nanpercentile_linear, bit-identical to numpy method='linear').

Partial aggregates and merged aggregates share one schema (npz + meta json), so merging can
proceed level by level in any grouping (e.g. (A+B)+(C+D) equals ((A+B)+C)+D; the additivity of H1-H5 guarantees it).

Usage (cwd = repository root; module form python -m route2production_gpu.campaign.hieragg):
  ... partial <run_dir> -o <partial.npz> [--label W17]
  ... merge <out.npz> --partial <p.npz> [--partial ...]
  ... finalize <merged.npz> -o <summary.json> [--curves-out curves.csv]
                             --expect-shots N --expect-chunks N

Identity is two-layered (see campaign.identity): partial records the A layer (missing = rejected) plus the
B layer; merge gates only on the A layer (algo_sha and its components + manifest model keys/
circuit); the B-layer union and diffs are written into the merged meta's builds/build_diffs (bookkeeping report, never blocking).

Completeness discipline:
- partial rejects out-of-range chunks (in-place reruns stacking products = the root of double counting);
- merge asserts (seed, chunk) identity dedup: one seed in two inputs, or one directory mounted under
  two wave_ids, are all rejected (chunks_by_seed coverage travels with the merged file, still checkable after multi-level merges);
- finalize REQUIRES --expect-shots/--expect-chunks (there is no "partial" field; missing/extra chunks
  can only be caught against explicit expectations).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import common
from . import identity as _ident

CONFIDENCES = ("g_eff", "g_eff_aug")
TIMING_COLS = ("relay_cpu_s", "soft_cpu_s")
#: Cap on timing-sorted runs kept in a merged file (beyond it, pairwise merging of the smallest;
#: exact quantiles only need each run sorted - merging runs never changes the value domain)
MAX_RUNS = 64


# =====================================================================================
# Read/write schema of partial aggregates
# =====================================================================================
#: meta json keys; numeric sums are always {name}_hi/{name}_lo (double-double components)
def _meta_sums(*names):
    return [f"{n}_{s}" for n in names for s in ("hi", "lo")]


def _id_ranges(ids) -> list[list[int]]:
    """Ascending index set -> closed-interval list [[a,b],...] (compact; the (seed,chunk) coverage representation inside meta)."""
    out: list[list[int]] = []
    for i in sorted(int(x) for x in ids):
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def _ranges_count(rs: list[list[int]]) -> int:
    return sum(int(b) - int(a) + 1 for a, b in rs)


def build_partial(run_dir: Path, label: str | None = None) -> dict:
    """Scan one wave (or rollup) directory -> a partial-aggregation dict (npz arrays + meta json string).

    Every chunk goes through common.load_chunk_checked (five invariants; violation = corrupt -> ChunkError,
    the caller maps it to the recompute list); read-only, nothing is written into the run directory.
    Out-of-range chunks (beyond the plan ids, stacked by an in-place rerun) are
    hard-rejected here - the same extra check as rollup; missing ids are allowed (a partial file may cover a
    half-finished wave); completeness is enforced by finalize's mandatory --expect-shots/--expect-chunks."""
    run_dir = Path(run_dir)
    man = common.read_manifest(run_dir)
    P, circ = man["params"], man["circuit"]
    if int(P["route"]) != 2 or P.get("state", "T") != "T":
        raise common.ChunkError(f"{run_dir}: only route 2 T is supported (route={P.get('route')}, state={P.get('state')})")
    nring = int(circ["num_rings"])
    items, problems = common.scan_wave_chunks(run_dir)
    want = common.expected_n_chunks(int(P["shots"]), int(P["chunk"]))
    present = {ci for ci, _ in items}
    missing = sorted(set(range(want)) - present)
    extra = sorted(present - set(range(want)))
    if problems:
        raise common.ChunkError(f"{run_dir}: " + "; ".join(problems))
    if extra:
        raise common.ChunkError(
            f"{run_dir}: out-of-range chunks {extra[:8]}{'...' if len(extra) > 8 else ''}"
            f"(plan {want}, id domain [0, {want}); extras = stacked products of an in-place rerun, refusing to aggregate")
    ident = common.manifest_identity(man, run_dir)
    bad = common.identity_problems(ident)
    if not bad and ident["algo"] is None:
        bad = common.bench_result_problems(run_dir, int(P["shots"]))   # bench-only wave: the bench must have passed
    if bad:
        raise common.ChunkError(f"{run_dir}: " + "; ".join(bad) + "; cannot enter the hierarchical bookkeeping")
    builds = common.read_identity(man, run_dir)["builds"]
    N = na = dec_cnt = dok_acc = conv_acc = 0
    sf1, sf2 = common.Comp2(), common.Comp2()          # independent instances (no aliasing)
    spr1, spr2 = common.Comp2(), common.Comp2()
    sring = [common.Comp2() for _ in range(nring)]
    tables: dict[str, common.TauTable] = {}
    runs: dict[str, list[np.ndarray]] = {c: [] for c in TIMING_COLS}
    tsum = {c: common.Comp2() for c in TIMING_COLS}
    tcnt = {c: 0 for c in TIMING_COLS}
    for ci, f in items:                                   # ascending ci = gid order
        arr, n = common.load_chunk_checked(f, P, nring)
        acc = arr["accepted"].astype(bool)
        f64 = arr["fail_prob"].astype(np.float64)
        rings = arr["fail_prob_rings"].astype(np.float64)
        pr = rings.mean(axis=1)
        N += n
        na += int(acc.sum())
        dec_cnt += int(arr["decoded"].sum())
        dok_acc += int(arr["decode_ok"][acc].sum())
        conv_acc += int(arr["converged"][acc].sum())
        fa, ra, pra = f64[acc], rings[acc], pr[acc]
        _add_cum(sf1, fa); _add_cum(sf2, fa * fa)
        _add_cum(spr1, pra); _add_cum(spr2, pra * pra)
        for j in range(nring):
            _add_cum(sring[j], ra[:, j])
        for conf in CONFIDENCES:
            t = common.TauTable.build(arr[conf].astype(np.float64)[acc], fa, pra, ra)
            tables[conf] = t if conf not in tables else common.TauTable.merge([tables[conf], t])
        for col in TIMING_COLS:
            v = np.asarray(arr[col], dtype=np.float32)[acc]
            v = v[~np.isnan(v)]                          # drop NaN only (nanmean/nanpercentile semantics; +-inf kept)
            if v.size:
                runs[col].append(np.sort(v))
                _add_cum(tsum[col], v.astype(np.float64))
                tcnt[col] += int(v.size)
    # timing.jsonl (deduplicated by chunk within the wave, same as settle.timing_stats)
    tm = _timing_rows(run_dir, items)
    meta = {
        "kind": "bc_campaign_hieragg_partial", "version": 1, "label": label or run_dir.name,
        "seed": int(P["seed"]), "dir": str(run_dir), "chunks": [ci for ci, _ in items],
        "chunks_by_seed": {str(int(P["seed"])): _id_ranges(present)},
        "chunks_missing": missing, "shots_plan": int(P["shots"]), "chunk_size": int(P["chunk"]),
        "min_layer": int(P["min_layer"]), "nring": nring,
        "identity": ident, "builds": builds,
        "relay_params_status": P.get("relay_params_status"), "aug_c_status": P.get("aug_c_status"),
        "l": P.get("l"), "code": circ.get("code"), "check": circ.get("check"),
        "num_observables": int(circ["num_observables"]),
        "counts": {"N": N, "na": na, "decoded": dec_cnt, "decode_ok_acc": dok_acc,
                   "converged_acc": conv_acc},
        "sums": {"sf1": sf1, "sf2": sf2, "spr1": spr1, "spr2": spr2,
                 "sring": [sring[j] for j in range(nring)],
                 **{f"t_{c}": tsum[c] for c in TIMING_COLS}},
        "tcnt": {c: tcnt[c] for c in TIMING_COLS},
        "timing": tm,
    }
    out = {"meta": np.array(json.dumps(meta, ensure_ascii=False, default=_json_comp2))}
    for conf, t in tables.items():
        for k, v in _table_arrays(t).items():
            out[f"tau_{conf}__{k}"] = v
    for c in TIMING_COLS:
        for i, r in enumerate(_consolidate_runs(runs[c])):
            out[f"run_{c}__{i}"] = r
    return out


def _add_cum(acc: common.Comp2, x: np.ndarray) -> None:
    """Fold an array's (compensated) total into acc - the last position of cumsum_compensated is the near-exact total."""
    if len(x) == 0:
        return
    h, l = common.cumsum_compensated(np.asarray(x, dtype=np.float64))
    # rv-campaign-tools MEDIUM fix: a bare hi+=/lo+= would discard this step's TwoSum
    # rounding loss (measured global relative error 2.3e-16, constructed worst case 3.5e-15,
    # ~1e15 above the u^2 bound); fold through the compensated add2 instead, keeping |lo| <= u*|hi| throughout.
    acc.add2(common.Comp2(float(h[-1]), float(l[-1])))


def _json_comp2(o):
    if isinstance(o, common.Comp2):
        return {"hi": o.hi, "lo": o.lo}
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(type(o))


def _timing_rows(run_dir: Path, items) -> dict:
    """Wave-local version of settle.timing_stats: deduplicate by chunk keeping the last, returning additive statistics."""
    f = Path(run_dir) / "timing.jsonl"
    rows = {}
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["chunk"]] = r
    if not rows:
        return None
    out = {"chunks": len(rows), "shots": sum(r["n"] for r in rows.values()),
           "cpu_s_total": sum(r["cpu_s"] for r in rows.values()),
           "wall_s_total": sum(r["wall_s"] for r in rows.values()),
           "cache_keys": sorted(rows[next(iter(rows))]) if rows else []}
    tot = {k: sum(int(r.get(k, 0)) for r in rows.values())
           for k in ("decoded", "unique", "row_hits", "row_misses", "sector_hits", "sector_misses")}
    out["cache_tot"] = tot
    return out


def _table_arrays(t: common.TauTable) -> dict:
    return {"tau": np.asarray(t.tau), "n_keep": np.asarray(t.n_keep),
            "f1_hi": t.f1_hi, "f1_lo": t.f1_lo, "f2_hi": t.f2_hi, "f2_lo": t.f2_lo,
            "pr1_hi": t.pr1_hi, "pr1_lo": t.pr1_lo, "pr2_hi": t.pr2_hi, "pr2_lo": t.pr2_lo,
            "ring_hi": t.ring_hi, "ring_lo": t.ring_lo}


def _table_from_npz(z, conf: str, nring: int) -> common.TauTable:
    return common.TauTable(tau=z[f"tau_{conf}__tau"], n_keep=z[f"tau_{conf}__n_keep"],
                           f1_hi=z[f"tau_{conf}__f1_hi"], f1_lo=z[f"tau_{conf}__f1_lo"],
                           f2_hi=z[f"tau_{conf}__f2_hi"], f2_lo=z[f"tau_{conf}__f2_lo"],
                           pr1_hi=z[f"tau_{conf}__pr1_hi"], pr1_lo=z[f"tau_{conf}__pr1_lo"],
                           pr2_hi=z[f"tau_{conf}__pr2_hi"], pr2_lo=z[f"tau_{conf}__pr2_lo"],
                           ring_hi=z[f"tau_{conf}__ring_hi"], ring_lo=z[f"tau_{conf}__ring_lo"],
                           nring=nring)


def _consolidate_runs(runs: list[np.ndarray]) -> list[np.ndarray]:
    """When the run count exceeds MAX_RUNS, pairwise-merge the smallest runs (pure sorted merge, value-preserving)."""
    import heapq                                        # noqa: PLC0415
    if len(runs) <= MAX_RUNS:
        return runs
    h = [(len(r), i, r) for i, r in enumerate(runs)]
    heapq.heapify(h)
    while len(h) > MAX_RUNS:
        _, _, a = heapq.heappop(h)
        _, _, b = heapq.heappop(h)
        heapq.heappush(h, (len(a) + len(b), -1, np.sort(np.concatenate([a, b]))))
    return [r for _, _, r in sorted(h, key=lambda t: t[1])]


def save_partial(obj: dict, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **obj)
    tmp.replace(path)


def build_and_save_partial(run_dir: Path, out: Path, label: str | None = None) -> None:
    """Functional form of CLI `partial` (tests/library calls)."""
    save_partial(build_partial(run_dir, label), Path(out))


def merge_and_save(paths: list[Path], out: Path) -> None:
    """Functional form of CLI `merge`."""
    save_partial(merge_partials([Path(p) for p in paths]), Path(out))


def load_partial(path: Path) -> tuple[dict, dict]:
    """-> (meta dict, npz arrays dict)."""
    with np.load(Path(path)) as z:
        arrs = {k: z[k] for k in z.files}
    return json.loads(str(arrs.pop("meta"))), arrs


# =====================================================================================
# Merging (H1-H5: counts by integer addition, sums by Comp2 addition, tau tables row-wise on the union grid, runs concatenated)
# =====================================================================================
def merge_partials(paths: list[Path]) -> dict:
    metas, arrss = [], []
    for p in paths:
        m, a = load_partial(p)
        metas.append(m)
        arrss.append(a)
    m0 = metas[0]
    nring = int(m0["nring"])
    for lab, m in zip(paths, metas):
        if int(m["nring"]) != nring:
            raise common.ChunkError(f"{lab}: nring {m['nring']} ≠ {nring}")
        d = common.identity_diffs(m["identity"], m0["identity"], str(m["label"]), str(m0["label"]))
        if d:
            raise common.ChunkError(f"{lab}: A-layer identity mismatch {d}")
    # ---- (seed, chunk) identity dedup ----
    # The same partial passed twice, one wave directory aggregated twice, or one directory mounted under
    # two wave_ids: counts double while set-deduplication of seeds cannot see it. Triple assertion
    # here (one wave one seed + a single seed per input + disjoint chunk coverages) rejects every
    # double-counting path at the merge layer; coverage travels with the merged file as compact chunks_by_seed intervals, still checkable after multi-level merges.
    owner: dict[int, str] = {}
    cov: dict[int, list[list[int]]] = {}
    for p, m in zip(paths, metas):
        seeds = [int(x) for x in m.get("seeds", [m.get("seed")])]
        if not seeds:
            raise common.ChunkError(f"{p}: merge input carries no seed information, rejected")
        # One wave one seed: the same seed arriving through two inputs = the same wave twice
        # (a per-chunk double count), no different from passing one partial twice or mounting one
        # directory under two wave_ids - rejected. (A merged file legitimately aggregates many seeds; multi-level merging is unaffected; only seed-level duplication is forbidden.)
        for sd in seeds:
            if sd in owner:
                raise common.ChunkError(
                    f"{p}: seed {sd} duplicates {owner[sd]} - the same wave entering twice = a per-chunk double count"
                    "(dedup guard), rejected")
            owner[sd] = str(p)
        cbs = m.get("chunks_by_seed")
        if cbs is None:
            if "chunks" in m and len(seeds) == 1:    # wave-level file without chunks_by_seed: derive from chunks
                cbs = {str(seeds[0]): _id_ranges(m["chunks"])}
            else:
                raise common.ChunkError(
                    f"{p}: no chunks_by_seed (merged file without this field); chunk identity unverifiable;"
                    "rebuild the partial from wave directories before merging")
        for sd in seeds:
            rs = [list(r) for r in cbs.get(str(sd), [])]
            if not rs:
                raise common.ChunkError(f"{p}: chunks_by_seed lacks the coverage of seed {sd}, rejected")
            if sd in cov:                            # defensive: the same seed's coverage appears twice
                raise common.ChunkError(f"{p}: the chunk coverage of seed {sd} intersects {owner[sd]}, rejected")
            cov[sd] = rs
    counts = {k: sum(int(m["counts"][k]) for m in metas) for k in m0["counts"]}

    def c2add(name):
        acc = common.Comp2()
        for m in metas:
            acc.add2(common.Comp2(m["sums"][name]["hi"], m["sums"][name]["lo"]))
        return acc

    def c2add_ring(j: int):
        acc = common.Comp2()
        for m in metas:
            acc.add2(common.Comp2(m["sums"]["sring"][j]["hi"], m["sums"]["sring"][j]["lo"]))
        return acc

    sums = {n: c2add(n) for n in ("sf1", "sf2", "spr1", "spr2", *(f"t_{c}" for c in TIMING_COLS))}
    sums["sring"] = [c2add_ring(j) for j in range(nring)]
    tables = {conf: common.TauTable.merge([_table_from_npz(a, conf, nring) for a in arrss])
              for conf in CONFIDENCES}
    runs = {c: _consolidate_runs([a[f"run_{c}__{i}"] for a in arrss for i in _run_ids(a, c)])
            for c in TIMING_COLS}
    tcnt = {c: sum(int(m["tcnt"][c]) for m in metas) for c in TIMING_COLS}
    tm = None
    if all(m["timing"] is not None for m in metas):
        tm = {"chunks": sum(m["timing"]["chunks"] for m in metas),
              "shots": sum(m["timing"]["shots"] for m in metas),
              "cpu_s_total": sum(m["timing"]["cpu_s_total"] for m in metas),
              "wall_s_total": sum(m["timing"]["wall_s_total"] for m in metas),
              "cache_tot": {k: sum(m["timing"]["cache_tot"][k] for m in metas)
                            for k in m0["timing"]["cache_tot"]}}
    chunks_done = sum(len(m["chunks"]) if "chunks" in m else int(m.get("chunks_done", 0))
                      for m in metas)                     # merged files record chunks_done, wave files record chunks
    builds = common.merge_builds(*(m.get("builds") for m in metas))
    cbs_cov = {str(sd): cov[sd] for sd in sorted(cov)}
    n_cov = sum(_ranges_count(rs) for rs in cbs_cov.values())
    if n_cov != chunks_done:
        raise common.ChunkError(
            f"chunk coverage ({n_cov}) disagrees with the counts-reported chunks_done ({chunks_done}) - "
            "the merge inputs contradict themselves (dedup guard), rejected")
    meta = {**{k: m0[k] for k in ("kind", "version", "min_layer", "nring", "identity",
                                  "relay_params_status", "aug_c_status", "l", "code", "check",
                                  "num_observables", "shots_plan", "chunk_size")},
            "label": "+".join(str(m["label"]) for m in metas),
            "sources": [str(m["label"]) for m in metas],
            "seeds": sorted({int(x) for m in metas for x in m.get("seeds", [m.get("seed")])}),
            "counts": counts, "sums": sums, "tcnt": tcnt, "timing": tm,
            "chunks_done": chunks_done, "chunks_by_seed": cbs_cov,
            "builds": builds, "build_diffs": _ident.build_diffs(builds),
            "chunks_missing": sorted({ci for m in metas for ci in m.get("chunks_missing", [])})}
    out = {"meta": np.array(json.dumps(meta, ensure_ascii=False, default=_json_comp2))}
    for conf, t in tables.items():
        for k, v in _table_arrays(t).items():
            out[f"tau_{conf}__{k}"] = v
    for c in TIMING_COLS:
        for i, r in enumerate(runs[c]):
            out[f"run_{c}__{i}"] = r
    return out


def _run_ids(a: dict, col: str) -> list[int]:
    return sorted(int(k.rsplit("__", 1)[1]) for k in a if k.startswith(f"run_{col}__"))


# =====================================================================================
# Final stage: a campaign summary isomorphic value-by-value to settle.write_summary_route2
# =====================================================================================
def finalize(merged_path: Path, *, expect_shots: int | None = None,
             expect_chunks: int | None = None) -> tuple[dict, list[tuple]]:
    """-> (summary dict, curves rows). Reproduces the output structure of write_summary_route2
    key by key; every number is read out of the merged file through H1-H7.

    The CLI (main) forces --expect-shots/--expect-chunks
    (omitting them would leave both defenses empty and double counting invisible); the functional
    form keeps the optional defaults for existing tests, but production entry points always go
    through the CLI. The summary has no "partial" field: the single completeness criterion = a mismatched expect argument raises ChunkError."""
    meta, arrs = load_partial(merged_path)
    settle, ac = common.settle_shared()
    wilson = ac.wilson_interval
    wilson_vec = ac.wilson_interval_vec
    select_index = ac._select_index
    targets = settle.TARGETS

    N = int(meta["counts"]["N"]); na = int(meta["counts"]["na"])
    nring = int(meta["nring"])
    sf1, sf2 = _c2(meta, "sf1"), _c2(meta, "sf2")
    spr1, spr2 = _c2(meta, "spr1"), _c2(meta, "spr2")
    if expect_shots is not None and N != int(expect_shots):
        raise common.ChunkError(f"merged file N={N} != expected {expect_shots}")
    chunks_done = int(meta.get("chunks_done", len(meta.get("chunks", []))))
    if expect_chunks is not None and chunks_done != int(expect_chunks):
        raise common.ChunkError(f"merged file chunks={chunks_done} != expected {expect_chunks}")
    n_chunks_total = expect_chunks or chunks_done

    def prob_entry(s1: common.Comp2, s2: common.Comp2, n: int, n_total: int) -> dict:
        if n == 0:
            return {"n_keep": 0, "retention": 0.0, "fail_count": 0.0, "err": None,
                    "err_se": None, "err_ci95": None}
        v1, v2 = s1.value(), s2.value()
        m = v1 / n
        return {"n_keep": n, "retention": n / n_total, "fail_count": v1, "err": m,
                "err_se": float(np.sqrt(max(0.0, v2 / n - m * m) / n)),
                "err_ci95": list(wilson(v1, n))}

    def curve_from_table(t: common.TauTable, which: str) -> dict:
        t = t.ascending()
        nk = np.asarray(t.n_keep)
        if len(nk) == 0:
            empty_f = np.zeros(0)
            return {"tau": np.zeros(0), "n_keep": np.zeros(0, int), "retention": empty_f,
                    "fail_count": empty_f, "err": empty_f, "err_lo": empty_f,
                    "err_hi": empty_f, "err_se": empty_f}
        s1 = getattr(t, f"{which}1_hi") + getattr(t, f"{which}1_lo")
        s2 = getattr(t, f"{which}2_hi") + getattr(t, f"{which}2_lo")
        err = s1 / nk
        lo, hi = wilson_vec(s1, nk)
        return {"tau": np.asarray(t.tau), "n_keep": nk, "retention": nk / N,
                "fail_count": s1, "err": err, "err_lo": lo, "err_hi": hi,
                "err_se": np.sqrt(np.maximum(0.0, s2 / nk - err * err) / nk)}

    def point_with_se(curve: dict, target: float, conservative: bool) -> dict | None:
        j = select_index(curve, target, conservative=conservative)
        if j is None:
            return None
        nk = int(curve["n_keep"][j])
        nt = nk / float(curve["retention"][j])
        pt = {k: float(v[j]) for k, v in curve.items()}
        pt["retention_se"] = float(np.sqrt(pt["retention"] * (1 - pt["retention"]) / nt))
        pt["n_keep"] = nk
        return pt

    def per_ring_point(cur_block: dict, cur_pr: dict, tbl: common.TauTable, target: float,
                       conservative: bool) -> dict | None:
        j = select_index(cur_block, target, conservative=conservative)
        if j is None:
            return None
        nk = int(cur_pr["n_keep"][j])
        nt = nk / float(cur_pr["retention"][j])
        pt = {k: float(v[j]) for k, v in cur_pr.items()}
        pt["retention_se"] = float(np.sqrt(pt["retention"] * (1 - pt["retention"]) / nt))
        pt["n_keep"] = nk
        if int(cur_pr["n_keep"][j]) != int(cur_block["n_keep"][j]):
            raise AssertionError("per-ring working-point retention disagrees with the block-level curve")
        rings_mean = (np.asarray(tbl.ring_hi)[j] + np.asarray(tbl.ring_lo)[j]) / nk
        pt["rings"] = rings_mean.tolist()
        pt["block_fail_prob_err"] = float(cur_block["err"][j])
        return pt

    p_hard = na / N if N else 0.0
    W = str(int(meta["min_layer"]))
    row = {"hard_keep": na, "hard_retention": p_hard,
           "hard_retention_se": float(np.sqrt(p_hard * (1 - p_hard) / N)) if N else None}
    node = {"no_gap_filter": prob_entry(sf1, sf2, na, N)}
    curves, pr_curves, tables = {}, {}, {}
    for conf in CONFIDENCES:
        t = _table_from_npz(arrs, conf, nring).ascending()   # same direction as the curve (tau ascending); per-ring row sums are read at the curve's index
        tables[conf] = t
        cur = curve_from_table(t, "f")
        curves[conf] = cur
        node[conf] = {"targets": {f"{t_:.0e}": {
            "point": point_with_se(cur, t_, False),
            "wilson_upper": point_with_se(cur, t_, True)} for t_ in targets}}
    rings_all = np.array([_c2_list(meta, "sring", j).value() for j in range(nring)]) if nring else np.zeros(0)
    prn = None
    if nring:
        prn = {"selection": "fail_prob",
               "no_gap_filter": {**prob_entry(spr1, spr2, na, N),
                                 "rings": (rings_all / na).tolist() if na else None}}
        for conf in CONFIDENCES:
            cur_pr = curve_from_table(tables[conf], "pr")
            if not np.array_equal(np.asarray(cur_pr["tau"]), np.asarray(curves[conf]["tau"])):
                raise AssertionError("per_ring and fail_prob have different tau grids")
            pr_curves[conf] = cur_pr
            prn[conf] = {"targets": {f"{t_:.0e}": {
                "point": per_ring_point(curves[conf], cur_pr, tables[conf], t_, False),
                "wilson_upper": per_ring_point(curves[conf], cur_pr, tables[conf], t_, True)}
                for t_ in targets}}
    row["fail_prob"] = node
    row["per_ring_weighted"] = prn
    untuned = str(meta.get("relay_params_status") or "").startswith("untuned")
    s = {"WARNING": ("Relay parameters are untuned placeholders (" + str(meta.get("relay_params_status")) + "), c = 2.4 uncalibrated; "
                     "replace them with tuned values before production mining (switching/RUN.md route-2 section)") if untuned else None,
         "relay_params_status": meta.get("relay_params_status"),
         "aug_c_status": meta.get("aug_c_status"),
         "N": N, "windows": {W: row},
         "route": 2, "state": "T", "l": meta.get("l"), "code": meta.get("code"),
         "check": meta.get("check"), "num_observables": int(meta["num_observables"]),
         "num_rings": nring, "chunks_done": chunks_done, "chunks_total": n_chunks_total,
         "semantics": "fail_prob = magna's exact per-shot conditional failure probability (any of the 2l rings failing = block-level 1 - F; the task does not sample the terminal T-basis readout); "
                      "per_ring_weighted = the 2l-ring average of the exact per-ring conditional 1 - F_r (fail_prob_rings, moments of the same magna shot); "
                      "the working point is chosen by fail_prob and read at the same tau; rings = each ring's own value (null for batches whose chunks lack fail_prob_rings); "
                      "err = the mean of fail_prob over the accepted set, err_se = the standard error; err_ci95 / err_lo95 / err_hi95 = "
                      "the Wilson 95% interval with (sum fail_prob, n) plugged in (conservative); total_retention = hard post-selection (layer <= 3) x soft-filter acceptance"}
    s["decoded_fraction"] = float(meta["counts"]["decoded"] / N) if N else None
    s["decode_ok_fraction"] = (float(meta["counts"]["decode_ok_acc"] / na) if na else None)
    s["relay_converged_fraction"] = (float(meta["counts"]["converged_acc"] / na) if na else None)
    s["weights_all_one"] = True
    tm = meta.get("timing")
    if tm is not None and tm.get("shots"):
        n_t = tm["shots"]
        out_tm = {"chunks": tm["chunks"], "shots": n_t, "cpu_s_total": tm["cpu_s_total"],
                  "cpu_s_per_shot": tm["cpu_s_total"] / n_t,
                  "worker_wall_s_per_shot": tm["wall_s_total"] / n_t}
        tot = tm["cache_tot"]
        rq, sq = tot["row_hits"] + tot["row_misses"], tot["sector_hits"] + tot["sector_misses"]
        out_tm["cache"] = {**tot,
                           "row_hit_rate_unique": tot["row_hits"] / rq if rq else None,
                           "row_decoded_per_decoded_shot": tot["row_misses"] / tot["decoded"] if tot["decoded"] else None,
                           "sector_hit_rate": tot["sector_hits"] / sq if sq else None}
        if na:
            dc = {}
            for col, key in (("relay_cpu_s", "relay"), ("soft_cpu_s", "soft")):
                c = int(meta["tcnt"][col])
                sv = _c2(meta, f"t_{col}")
                runs = [arrs[k] for k in sorted(k for k in arrs if k.startswith(f"run_{col}__"))]
                dc[f"{key}_mean"] = sv.value() / c if c else float("nan")
                dc[f"{key}_p95"] = common.pooled_nanpercentile_linear(runs, 95) if c else float("nan")
            out_tm["decode_cpu_s_per_accepted"] = dc
        tm = out_tm
    s["timing"] = tm
    # curves.csv rows (same order and columns as write_summary_route2; thinning done the same way)
    rows = []
    for conf in CONFIDENCES:
        cur = curves.get(conf)
        if cur is None or len(cur["tau"]) == 0:
            continue
        keep_idx = np.unique(np.r_[np.linspace(0, len(cur["tau"]) - 1, 400).astype(int)])
        for metric, cc in (("fail_prob", cur), ("per_ring_weighted", pr_curves.get(conf))):
            if cc is None:
                continue
            for j in keep_idx:
                rows.append((W, metric, conf, cc["tau"][j], cc["n_keep"][j], cc["retention"][j],
                             cc["fail_count"][j], cc["err"][j], cc["err_lo"][j], cc["err_hi"][j],
                             cc["err_se"][j]))
    return s, rows


def _c2(meta: dict, name: str) -> common.Comp2:
    return common.Comp2(meta["sums"][name]["hi"], meta["sums"][name]["lo"])


def _c2_list(meta: dict, name: str, j: int) -> common.Comp2:
    return common.Comp2(meta["sums"][name][j]["hi"], meta["sums"][name][j]["lo"])


def curves_csv(rows: list[tuple]) -> str:
    out = "W,metric,confidence,tau,n_keep,total_retention,fail_count,err,err_lo95,err_hi95,err_se\n"
    for r in rows:
        out += ",".join(str(x) for x in r) + "\n"
    return out


# =====================================================================================
# CLI
# =====================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("partial", help="wave (or rollup) directory -> partial aggregate")
    p1.add_argument("run_dir")
    p1.add_argument("-o", "--out", required=True)
    p1.add_argument("--label", default=None)
    p2 = sub.add_parser("merge", help="partial (or already merged) files -> merged file (same schema, mergeable again)")
    p2.add_argument("out")
    p2.add_argument("--partial", action="append", required=True)
    p3 = sub.add_parser("finalize", help="merged file -> campaign summary (+curves)")
    p3.add_argument("merged")
    p3.add_argument("-o", "--out", required=True)
    p3.add_argument("--curves-out", default=None)
    p3.add_argument("--expect-shots", type=int, required=True,
                    help="expected sample count (required: a silent default makes double counting invisible)")
    p3.add_argument("--expect-chunks", type=int, required=True,
                    help="expected chunk count (required; missing/extra chunks are caught here)")
    args = ap.parse_args(argv)
    if args.cmd == "partial":
        obj = build_partial(Path(args.run_dir), args.label)
        save_partial(obj, Path(args.out))
        m = json.loads(str(obj["meta"]))
        print(f"[partial] {args.run_dir}: N={m['counts']['N']} na={m['counts']['na']} "
              f"chunks={len(m['chunks'])} → {args.out}")
        return 0
    if args.cmd == "merge":
        obj = merge_partials([Path(p) for p in args.partial])
        save_partial(obj, Path(args.out))
        m = json.loads(str(obj["meta"]))
        print(f"[merge] {'+'.join(m['sources'])}: N={m['counts']['N']} na={m['counts']['na']} → {args.out}")
        if len(m.get("builds") or {}) > 1:
            print(f"[build] B layer: {len(m['builds'])} build fingerprints (record only, never blocking):"
                  + "; ".join(m.get("build_diffs", [])[:6]))
        return 0
    s, rows = finalize(Path(args.merged), expect_shots=args.expect_shots,
                       expect_chunks=args.expect_chunks)
    common.atomic_write_json(Path(args.out), s)
    if args.curves_out:
        common.atomic_write_text(Path(args.curves_out), curves_csv(rows))
    w = next(iter(s["windows"]))
    print(json.dumps({"N": s["N"], "chunks": s["chunks_done"], "hard_retention":
                      s["windows"][w]["hard_retention"],
                      "timing": s["timing"] is not None}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
