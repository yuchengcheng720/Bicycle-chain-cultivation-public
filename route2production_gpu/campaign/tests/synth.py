# -*- coding: utf-8 -*-
"""Deterministic synthetic production-format wave-directory generator (tests only): field-by-field aligned
with the bench write_production_chunk on-disk format (the dtype/packing semantics of route2_magna.CHUNK_FIELDS) and the manifest/timing.jsonl structure.

Uses the real settle (switching ``run/settle.py``) to settle a summary.json inside the wave directory, making
synthetic waves isomorphic to the real campaign products (a local stand-in for the test gold standard).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from route2production_gpu.campaign import common
from route2production_gpu.campaign import identity as _ident
from route2production_gpu.config import campaign as CC

HERE = Path(__file__).resolve().parent

NRING = 10
NOBS = 20
CIRCUIT = {"code": "BC(5,13)", "code_full": "BC(5,13)=[[130,10]]", "check": "catm3z",
           "num_detectors": 1103, "num_observables": NOBS, "num_rings": NRING,
           "num_qubits": 375, "num_layers": 10, "num_postselect_detectors": 193}


def synth_chunk(rng: np.random.Generator, n: int, *, acc_rate: float = 0.3,
                tie_grid: float | None = 0.125, nan_conf: float = 0.0,
                nan_time: float = 0.05, exact01: float = 0.1) -> dict:
    """One synthetic chunk (five invariants satisfied; settle-able)."""
    acc = rng.random(n) < acc_rate
    na = int(acc.sum())
    fl = np.zeros(n, np.int32)
    fl[~acc] = rng.integers(1, 4, size=n - na).astype(np.int32)   # 1..3 -> rejected
    fl[acc] = rng.integers(4, 9, size=na).astype(np.int32)        # > min_layer
    rings = np.zeros((n, NRING), np.float64)
    f = np.zeros(n, np.float64)
    if na:
        rings[acc] = rng.random((na, NRING)) * 0.08 * 8e-4        # f ~ 1.6e-4 magnitude (aligned with the real data),
                                                               # all 5e-6..1e-3 target points non-None
        rmax, rsum = rings[acc].max(axis=1), rings[acc].sum(axis=1)
        u = rng.random(na)
        f[acc] = np.where(rng.random(na) < exact01, rmax,         # 0/1 boundaries and exact ties
                          rmax + (rsum - rmax) * u)
        f[acc] = np.minimum(f[acc], 1.0)
    arr = {"first_layer": fl, "accepted": acc, "decoded": acc.copy(),
           "fail_prob": f, "fail_prob_rings": rings, "weight": np.ones(n, np.float64)}
    for key in ("g_eff", "gap", "g_eff_aug", "gap_aug", "q_balanced", "relay_cpu_s", "soft_cpu_s"):
        arr[key] = np.full(n, np.nan, np.float32)
    arr["converged"] = np.zeros(n, bool)
    arr["decode_ok"] = np.zeros(n, bool)
    arr["iterations"] = np.full(n, -1, np.int32)
    if na:
        g = rng.random(na) * 4
        if tie_grid:                                              # heavy ties (the tau-row merge path)
            g = np.round(g / tie_grid) * tie_grid
        if nan_conf:
            g[rng.random(na) < nan_conf] = np.nan                 # non-finite -> the -inf tau row
        arr["g_eff"][acc] = g.astype(np.float32)
        aug = rng.random(na) * 4
        if tie_grid:
            aug = np.round(aug / (tie_grid * 2)) * tie_grid * 2
        arr["g_eff_aug"][acc] = aug.astype(np.float32)
        arr["gap"][acc] = (rng.random(na)).astype(np.float32)
        arr["gap_aug"][acc] = (rng.random(na)).astype(np.float32)
        arr["q_balanced"][acc] = (rng.random(na)).astype(np.float32)
        arr["converged"][acc] = rng.random(na) < 0.98
        arr["decode_ok"][acc] = rng.random(na) < 0.99
        arr["iterations"][acc] = rng.integers(1, 3000, na).astype(np.int32)
        t = (rng.random(na) * 8).astype(np.float32)
        t[rng.random(na) < nan_time] = np.nan                     # timing NaN (nanmean/p95 convention)
        arr["relay_cpu_s"][acc] = t
        arr["soft_cpu_s"][acc] = (rng.random(na) * 2).astype(np.float32)
    dets = np.zeros((0, NOBS), np.uint8) if na == 0 else (rng.random((na, NOBS)) < 0.5).astype(np.uint8)
    arr["acc_dets_packed"] = np.packbits(dets, axis=1, bitorder="little")
    arr["frame"] = np.zeros(n, np.uint64)
    return arr


# =====================================================================================
# Synthetic identity (A layer / B layer): the real package is not scanned; fixed components, for easy "same A different B" / "different A" contrasts
# =====================================================================================
SYNTH_SEED_BASE = 646000000


def synth_algo(*, shots_per_chunk: int = 256, seed_base: int = SYNTH_SEED_BASE, chunks_per_wave: int = 6,
               package_code_sha: str = "0" * 64, **over) -> dict:
    core = {"schema": CC.IDENTITY_SCHEMA, "package_code_sha": package_code_sha, "package_files": {},
            "defaults": {"SYNTH": 1}, "deps_code": {}, "assets": {}, "dem_lprime_sha256": None,
            "counting": {"basis": "synth"}, "shots_per_chunk": int(shots_per_chunk)}
    core.update({k: v for k, v in over.items() if k != "seed_domain"})
    core["core_sha"] = _ident.sha256_text(_ident.canonical_json(core))
    dom = over.get("seed_domain") or {"seed_base": int(seed_base), "chunks_per_wave": int(chunks_per_wave),
                                      "wave_seed_rule": CC.WAVE_SEED_RULE,
                                      "makeup_seed_offset": CC.MAKEUP_SEED_OFFSET,
                                      "makeup_slot_stride": CC.MAKEUP_SLOT_STRIDE,
                                      "makeup_wave_id_rule": CC.MAKEUP_WAVE_ID_RULE}
    out = {**core, "seed_domain": dom}
    out["algo_sha"] = _ident.sha256_text(_ident.canonical_json(out))
    return out


def synth_core(*, shots_per_chunk: int = 256, package_code_sha: str = "0" * 64, **over) -> dict:
    """The seed-independent core the bench records as manifest.identity.algo_core (equals the core of
    synth_algo with the same arguments)."""
    algo = synth_algo(shots_per_chunk=shots_per_chunk, package_code_sha=package_code_sha, **over)
    return _ident.core_of(algo)


def synth_build(host: str = "synth-host", torch: str | None = "2.5.1") -> dict:
    return {"schema": CC.BUILD_SCHEMA, "hostname": host, "torch": {"version": torch}, "gpus": None}


def stamp(run_dir: Path, *, algo: dict | None = None, build: dict | None = None, chunk: int = 256) -> None:
    _ident.write_sidecar(run_dir, algo or synth_algo(shots_per_chunk=chunk), build or synth_build())


def synth_wave(run_dir: Path, seed: int, n_chunks: int = 6, chunk: int = 256, *,
               acc_rate: float = 0.3, label_seed: int | None = None, settle: bool = True,
               timing_extra: bool = True, manifest_extra: dict | None = None,
               nan_conf: float = 0.0, algo: dict | None = None, build: dict | None = None,
               identity: bool = True) -> Path:
    """Generate one complete wave directory (chunks/ + manifest + timing.jsonl [+ settle summary]).

    label_seed is independent of the manifest seed (for building the "same seed, different data" negative control)."""
    run_dir = Path(run_dir)
    (run_dir / "chunks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(label_seed if label_seed is not None else seed)
    shots = n_chunks * chunk
    rows = []
    for ci in range(n_chunks):
        arr = synth_chunk(rng, chunk, acc_rate=acc_rate, nan_conf=nan_conf)
        np.savez(run_dir / "chunks" / f"chunk_{ci}.npz", **arr)
        r = {"chunk": ci, "n": chunk, "decoded": int(arr["accepted"].sum()),
             "unique": int(arr["accepted"].sum()), "wall_s": float(8 + rng.random()),
             "cpu_s": float(16 + rng.random() * 4), "pid": 4242,
             "row_hits": 0, "row_misses": int(arr["accepted"].sum()),
             "sector_hits": 3, "sector_misses": 40,
             "accepted": int(arr["accepted"].sum()),
             "relay_cpu_s": float(rng.random()), "soft_cpu_s": 0.0,
             "magna_cpu_s": float(rng.random() * 19), "maxrss_mb": 0}
        rows.append(r)
    man = {"params": {"route": 2, "state": "T", "l": 5, "p": 1e-3, "p_init": 3.356e-7,
                      "rounds": 7, "min_layer": 3, "shots": shots, "chunk": chunk,
                      "seed": int(seed), "task_seed": 777, "decode_backend": "gpu",
                      "sampler": "philox-gpu(synth-test)", "inproc": True,
                      "relay_params_status": "final: seven params frozen; synth",
                      "aug_c_status": "c = 2.4"},
           "circuit": dict(CIRCUIT),
           "pilot": "synth (campaign tools tests)",
           "semantics": "synth"}
    if manifest_extra:
        man["params"].update(manifest_extra)
    (run_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    (run_dir / "timing.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    if identity:
        stamp(run_dir, algo=algo, build=build, chunk=chunk)
    if settle:
        st, _ = common.settle_shared()
        st.write_summary(run_dir)
    return run_dir


def _manifest(seed: int, shots: int, chunk: int, extra: dict | None = None) -> dict:
    man = {"params": {"route": 2, "state": "T", "l": 5, "p": 1e-3, "p_init": 3.356e-7,
                      "rounds": 7, "min_layer": 3, "shots": int(shots), "chunk": int(chunk),
                      "seed": int(seed), "task_seed": 777, "decode_backend": "gpu",
                      "sampler": "philox-gpu(synth-test)", "inproc": True,
                      "relay_params_status": "final: seven params frozen; synth",
                      "aug_c_status": "c = 2.4"},
           "circuit": dict(CIRCUIT), "pilot": "synth (campaign tools tests)", "semantics": "synth"}
    if extra:
        man["params"].update(extra)
    return man


def _hist(vals: np.ndarray) -> np.ndarray:
    """Storage bin index: 0 = non-finite or < -48; 1..9216 = [-48+(k-1)/64, -48+k/64); 9217 = >= 96."""
    nb = common.hist_bins() or 9218
    v = np.asarray(vals, np.float64)
    k = np.zeros(v.size, np.int64)
    fin = np.isfinite(v)
    k[fin] = np.floor((v[fin] + 48.0) * 64.0).astype(np.int64) + 1
    k[fin & (v < -48.0)] = 0
    k[fin & (v >= 96.0)] = nb - 1
    return np.bincount(k, minlength=nb).astype(np.uint64)


def ref_chunk_digest(arrs) -> str:
    """Local reference implementation of the chunk content digest (the same definition): in CHUNK_FIELDS
    order, feed each field's name, NUL, dtype.str, repr(shape), NUL, C-contiguous raw bytes, take the md5 hex;
    the field set must equal CHUNK_FIELDS exactly. Production code uses only seam.bench_store.chunk_digest."""
    common.bootstrap_switching()
    from run.route2_magna import CHUNK_FIELDS          # noqa: PLC0415
    keys = set(arrs.files if hasattr(arrs, "files") else arrs)
    if keys != set(CHUNK_FIELDS):
        raise ValueError(f"chunk field set mismatch: {sorted(keys ^ set(CHUNK_FIELDS))}")
    h = hashlib.md5()
    for name in CHUNK_FIELDS:
        a = np.asarray(arrs[name])
        h.update(name.encode("utf-8") + b"\0")
        h.update(a.dtype.str.encode("ascii") + repr(a.shape).encode("ascii") + b"\0")
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def chunk_digest_impl():
    """Use bench_store.chunk_digest when present, else the local reference."""
    try:
        return common.chunk_digest_fn()
    except ImportError:
        return ref_chunk_digest


def synth_reduced_wave(run_dir: Path, seed: int, n_chunks: int = 6, chunk: int = 256, *,
                       shots: int | None = None, store: str = "reduced", private: str = "_work",
                       acc_rate: float = 0.3, manifest_extra: dict | None = None,
                       algo: dict | None = None, build: dict | None = None, identity: bool = True,
                       n_cap_hit: int = 0) -> Path:
    """Synthesize a "new storage" wave directory: <run_dir>/<private>/{wave_reduced.npz, manifest.json}
    [+ chunks/chunk_{i:06d}.npz (store=full)]; identity.json at the run_dir root (the layout of the archived production waves).
    chunk_digest = the chunk's content digest (chunk_digest_impl(); not a file md5 - npz zip headers carry timestamps)."""
    common.bootstrap_switching()
    from run.route2_magna import CHUNK_FIELDS          # noqa: PLC0415
    run_dir = Path(run_dir)
    pdir = run_dir / private
    pdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    shots = int(shots if shots is not None else n_chunks * chunk)
    n_chunks = common.expected_n_chunks(shots, chunk)
    digest = chunk_digest_impl()
    dgs, flh, rows = [], [], {f: [] for f in CHUNK_FIELDS}
    rows_chunk, rows_index = [], []
    g_all, ga_all = [], []
    n_acc = 0
    for ci in range(n_chunks):
        n = min(chunk, shots - ci * chunk)
        arr = synth_chunk(rng, n, acc_rate=acc_rate)
        arr = {f: arr[f] for f in CHUNK_FIELDS}
        buf = io.BytesIO()
        np.savez(buf, **arr)
        b = buf.getvalue()
        dgs.append(digest(arr))
        if store == "full":
            (pdir / "chunks").mkdir(exist_ok=True)
            (pdir / "chunks" / f"chunk_{ci:06d}.npz").write_bytes(b)
        flh.append(np.bincount(arr["first_layer"], minlength=CC.FIRST_LAYER_HIST_COLS)[:CC.FIRST_LAYER_HIST_COLS])
        acc = arr["accepted"]
        n_acc += int(acc.sum())
        g_all.append(arr["g_eff"][acc])
        ga_all.append(arr["g_eff_aug"][acc])
        sel = acc & ((arr["fail_prob"] != 0) | np.any(arr["fail_prob_rings"] != 0, axis=1))
        idx = np.flatnonzero(sel)
        acc_rank = np.cumsum(acc) - 1
        for f in CHUNK_FIELDS:
            rows[f].append(arr[f][acc_rank[idx]] if f == "acc_dets_packed" else arr[f][idx])
        rows_chunk.append(np.full(idx.size, ci, np.int64))
        rows_index.append(idx.astype(np.int64))
    out = {"n_shots": np.int64(shots), "n_accepted": np.int64(n_acc), "n_cap_hit": np.int64(n_cap_hit),
           "chunk_ids": np.arange(n_chunks, dtype=np.int64), "chunk_digest": np.array(dgs, dtype="S32"),
           "first_layer_hist": np.stack(flh).astype(np.int64),
           "hist_g_eff": _hist(np.concatenate(g_all)), "hist_g_eff_aug": _hist(np.concatenate(ga_all)),
           "rows_chunk": np.concatenate(rows_chunk), "rows_index": np.concatenate(rows_index)}
    for f in CHUNK_FIELDS:
        out[f"rows_{f}"] = np.concatenate(rows[f])
    np.savez(pdir / CC.WAVE_REDUCED_NAME, **out)
    (pdir / "manifest.json").write_text(json.dumps(_manifest(seed, shots, chunk, manifest_extra),
                                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if identity:
        stamp(run_dir, algo=algo, build=build, chunk=chunk)
    return run_dir


def synth_bench_wave(run_dir: Path, seed: int, n_chunks: int = 3, chunk: int = 64, *,
                     store: str = "reduced", core: dict | None = None, build: dict | None = None,
                     passed: bool = True, n_total: int | None = None) -> Path:
    """A wave directory laid out exactly as ``seam/bench_twopass_fullgpu.py`` writes it, with nothing added:

        <run_dir>/manifest.json   (identity = {"algo_core", "build"} only)
        <run_dir>/timing.jsonl
        <run_dir>/wave_reduced.npz
        <run_dir>/_work/result.npz  (the bench result: __result__ JSON with "pass" and "n_total")
        [<run_dir>/chunks/chunk_{i:06d}.npz  (store=full)]

    There is no identity.json and no _COMPLETE marker."""
    run_dir = Path(run_dir)
    synth_reduced_wave(run_dir, seed, n_chunks, chunk, store=store, private="", identity=False)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    man["params"]["store"] = store
    man["identity"] = {"algo_core": core or synth_core(shots_per_chunk=chunk), "build": build or synth_build()}
    man["runtime_env"] = {"cuda_visible_devices": None, "engine_cache_dir": None, "log_level": "INFO",
                          "mps": {}, "numa_node": None, "low_vram": False}
    (run_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=str) + "\n",
                                           encoding="utf-8")
    (run_dir / "timing.jsonl").write_text("", encoding="utf-8")
    shots = n_chunks * chunk
    res = {"gate": "bench_twopass_fullgpu", "pass": bool(passed),
           "n_total": int(shots if n_total is None else n_total)}
    (run_dir / "_work").mkdir()
    np.savez_compressed(run_dir / "_work" / "result.npz", __result__=np.array(json.dumps(res)),
                        agg_total=np.zeros((0, 3)), names=np.array([], dtype="U1"))
    return run_dir
