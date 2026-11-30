# -*- coding: utf-8 -*-
"""Route 2 T-block GPU whole-chain production bench (one invocation = one wave). The production
subset of the authors' GPU development bench of the same name.

Entry point::

    python -m route2production_gpu.seam.bench_twopass_fullgpu \\
        --seed S --n-total N --chunk C --production-out DIR [--store {reduced,full}]

Only the production form is kept (source: zero env + ``--inproc --decode-backend gpu --no-stats --production-out``):
- each chunk has three phases: A = the PASS1 light kernel (Pass1V2 graph replay; with gid0 == 0 a background kernel<->host bitwise differential hard gate)
  + the batched correction pass of candidate shots (``capture_many_supplied``, zero frames) + the leakage gate; B =
  ``GpuDecodeBackend.decode_batch`` on the dedicated decode thread T; C = the main-thread batched pass3 (frame matrix) + the five gates + the samples recomputation gate
  (chunk 0 cross-checked against the per-shot matmul) + stream repack + EVAL (NVRTC 13 queries, replaced lanes, device
  settlement with a host-mirror differential) + the exact rational derive cross-check + chunk assembly.
- Orchestration = the decode-thread form: A(0), B(0), A(1); loop i: wait B(i) -> submit B(i+1) (for i == 0 after C(0))
  -> C(i) -> A(i+2). CHAIN_OVERLAP and PREFETCH are off (config.driver form constants).
- Persistence: per chunk compute chunk_digest over the content (``BS.serialize_chunk``); ``--store full`` additionally writes the same
  bytes to ``chunks/chunk_{i:06d}.npz`` and runs settle ``write_summary`` at the end; both modes write ``wave_reduced.npz``.

Not in this bench: a per-shot path, statistic gates and sequential re-judging, a torch subprocess protocol,
``--resume`` and checkpoint files, a disk middleware arm, a CPU decode arm, and algorithm env toggles.

Product layout (``--production-out`` must not exist or be an empty directory)::

    <DIR>/manifest.json  timing.jsonl  wave_reduced.npz  [chunks/chunk_000000.npz …  summary.json …]
    <DIR>/_work/result.npz   (the GateFile result: __result__ / agg_total / names)

Exit codes: 0 = all gates passed; 1 = gate failure (leakage/settlement differential/count mismatch); 2 = refused
(arguments, non-empty output directory, decode-seam contract mismatch, env violations). The last two stdout lines = the GateFile JSON line + the pass1 graph-replay self-attestation line.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from route2production_gpu import _paths
from route2production_gpu.config import defaults as D
from route2production_gpu.config.driver import (RuntimeEnvError, cuda_graphs_enabled, engine_cache_dir, relay_asset,
                                                runtime_env)

LEAK_BITS = np.array(sorted(set(D.LEAK_BITS)), np.int64)
LEAK_MASK = np.zeros(D.NSYN, bool)
LEAK_MASK[LEAK_BITS] = True

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}


class _SeamFail(Exception):
    """Decode-seam construction-time contract mismatch (version/fingerprint/gate flags); the main thread raises a loud GateFile + exit code 2."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


# =====================================================================================
# pass3 helpers
# =====================================================================================
_PASS3_GATE_SELFCHECKED = False


def _pass3_recompute_batched(det_rec: np.ndarray, recs: np.ndarray) -> np.ndarray:
    """Batched samples->detectors recomputation for pass3: recs (n,nsamp) in {0,1} -> (n,n_det) uint8,
    result == per-row (det_rec @ rec) & 1 (GF(2)). XOR-of-selected-packed-columns == the GF(2) matrix product;
    128 rows per block to cap temporary peaks; first use is guarded by the _pass3_gate_selfcheck small random cross-check."""
    packed = np.packbits(det_rec.T, axis=1, bitorder="little")       # (nsamp, nB)
    sel = recs != 0                                                   # (n, nsamp)
    out = np.empty((recs.shape[0], packed.shape[1]), np.uint8)
    for s in range(0, recs.shape[0], 128):
        out[s:s + 128] = np.bitwise_xor.reduce(
            np.where(sel[s:s + 128, :, None], packed[None, :, :], np.uint8(0)), axis=1)
    return np.unpackbits(out, axis=1, bitorder="little")[:, :det_rec.shape[0]]


def _pass3_gate_per_shot(det_rec: np.ndarray, recs_acc: list[np.ndarray],
                         dets_want: np.ndarray) -> np.ndarray:
    """Per-shot matmul comparison (batch-violation localization + the chunk 0 benchmark); returns the per-shot equality verdict (n,) bool."""
    return np.array([np.array_equal((det_rec @ recs_acc[j]) & 1, dets_want[j])
                     for j in range(len(recs_acc))])


def _pass3_gate_selfcheck(err_cls) -> None:
    """One-off small self-check of the batched gate (fixed seed): on small random GF(2), the XOR column-select path == the direct matmul."""
    global _PASS3_GATE_SELFCHECKED
    rng = np.random.default_rng(D.PASS3_GATE_SELFCHECK_SEED)
    a = rng.integers(0, 2, (37, 53)).astype(np.uint8)
    r = rng.integers(0, 2, (11, 53)).astype(np.uint8)
    ref = ((a.astype(np.int32) @ r.T.astype(np.int32)) & 1).T.astype(np.uint8)
    if not np.array_equal(_pass3_recompute_batched(a, r), ref):
        raise err_cls("pass3 trajectory gate batched self-check failed: XOR column select != GF(2) matmul")
    _PASS3_GATE_SELFCHECKED = True


def _u8(x) -> np.ndarray:
    """bytes/bytearray/ndarray -> a 1-D uint8 array (the uniform read side of batch-stream row bytes)."""
    if isinstance(x, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(x), np.uint8)
    return np.asarray(x, np.uint8).ravel()


def _pass3_batch_gates(gid0: int, acc_list: list, stream: dict, frames_mat: np.ndarray,
                       draw_offs: np.ndarray, draw_flat: np.ndarray,
                       d_true_mat: np.ndarray, sectors, err_cls) -> None:
    """Batched per-shot five gates (violation -> Route2AlignmentError, first violation located by gid):
    1 controller calls == 1; 2 controller bits == frame; 3 noise == draw; 4 sector == kernel (128-bit Python int);
    5 d == want trajectory stitching (kind==1 round observed == the d_true matrix)."""
    n = len(acc_list)

    def gid(j: int) -> int:
        return gid0 + acc_list[j]

    calls = np.asarray(stream["controller_calls"])
    bad = np.flatnonzero(calls != 1)
    if bad.size:
        raise err_cls(f"pass3 shot {gid(int(bad[0]))}: controller called {int(calls[bad[0]])} times")

    c_off = np.asarray(stream["controller_offsets"], np.int64)
    ctrl = np.asarray(stream["controller_bits"], np.int8)
    widths = np.diff(c_off)
    mism = None
    if widths.size and np.all(widths == widths[0]):
        mat = ctrl.reshape(n, int(widths[0]))
        bad = np.flatnonzero(~(mat == frames_mat).all(axis=1))
        mism = int(bad[0]) if bad.size else None
    else:
        for j in range(n):
            if not np.array_equal(ctrl[c_off[j]:c_off[j + 1]], frames_mat[j]):
                mism = j
                break
    if mism is not None:
        raise err_cls(f"pass3 shot {gid(mism)}: controller bits disagree with the frame")

    n_off = np.asarray(stream["noise_offsets"], np.int64)
    n_sel = np.asarray(stream["noise_selected"], np.int64)
    if not (np.array_equal(n_off, np.asarray(draw_offs, np.int64))
            and np.array_equal(n_sel, np.asarray(draw_flat, np.int64))):
        mism = None
        for j in range(n):
            if not np.array_equal(n_sel[n_off[j]:n_off[j + 1]],
                                  np.asarray(draw_flat, np.int64)[draw_offs[j]:draw_offs[j + 1]]):
                mism = j
                break
        if mism is None:
            mism = 0
        raise err_cls(f"pass3 shot {gid(mism)}:noise_selected ≠ draw")

    secs = list(stream["sector_coordinates"])
    mism = None
    for j in range(n):
        i = acc_list[j]
        if int(secs[j]) != (int(sectors[i][0]) | (int(sectors[i][1]) << 64)):
            mism = j
            break
    if mism is not None:
        raise err_cls(f"pass3 shot {gid(mism)}:sector ≠ kernel")

    r_off = np.asarray(stream["round_offsets"], np.int64)
    kinds = np.asarray(stream["round_kind"], np.int8)
    k1 = np.flatnonzero(kinds == 1)
    if k1.size != n:
        pos = np.searchsorted(k1, r_off)
        cnt = pos[1:] - pos[:-1]
        j = int(np.flatnonzero(cnt != 1)[0]) if (cnt != 1).any() else 0
        raise err_cls(f"pass3 shot {gid(j)}: controller called {int(cnt[j])} times")
    obs_rows = stream["round_obs_bytes"]
    try:
        stacked = np.stack([_u8(obs_rows[int(k)]) for k in k1])
    except ValueError:
        stacked = None
    if stacked is not None and np.array_equal(stacked, d_true_mat.astype(np.uint8)):
        return
    for j in range(n):
        row = _u8(obs_rows[int(k1[j])])
        if row.size != int(d_true_mat[j].size) or not np.array_equal(row, d_true_mat[j].astype(np.uint8)):
            raise err_cls(f"pass3 shot {gid(j)}: callback detectors disagree with the correction-pass truth (trajectory stitching)")
    raise err_cls(f"pass3 shot {gid(0)}: callback detectors disagree with the correction-pass truth (trajectory stitching)")


def _pass3_stream_arrays_from_batch(stream: dict, num_sampled: int) -> tuple[dict, int]:
    """Batch streams -> the pass-3 stream arrays (keys/shapes/dtypes 1:1 with the source per-shot path _build_stream_arrays)."""
    n = int(stream["count"])
    n_off = np.asarray(stream["noise_offsets"], np.int64)
    noise_flat = np.asarray(stream["noise_selected"], np.int64)
    r_off = np.asarray(stream["round_offsets"], np.int64)
    R = int((r_off[1:] - r_off[:-1]).max()) if n else 0
    kinds_all = np.asarray(stream["round_kind"], np.int8)
    drawn_all = np.asarray(stream["round_drawn"], np.uint8)
    widths_all = np.asarray(stream["round_width"], np.int32)
    word_rows, obs_rows = stream["round_word_bytes"], stream["round_obs_bytes"]
    samples_rows = stream["samples"]
    prop_ints = stream["proposal_denominator"]
    wn_ints, wd_ints = stream["weight_n"], stream["weight_d"]
    sci_m_all = np.asarray(stream["weight_scientific_mantissa"], np.float64)
    sci_e_all = np.asarray(stream["weight_scientific_exponent"], np.int64)
    contra_all = stream["contradictions"]

    m1 = max(n, 1)
    r1 = max(R, 1)
    round_kind = np.full((m1, r1), -1, np.int8)
    round_drawn = np.zeros((m1, r1), np.uint8)
    round_bits = np.zeros((m1, r1), np.int32)
    round_len = np.zeros((m1, r1), np.int32)
    obs_len = np.zeros((m1, r1), np.int32)
    word_blobs, obs_blobs = [], []
    for j in range(n):
        base = int(r_off[j])
        for k in range(base, int(r_off[j + 1])):
            jx = k - base
            round_kind[j, jx] = int(kinds_all[k])
            round_drawn[j, jx] = int(drawn_all[k])
            round_bits[j, jx] = int(widths_all[k])
            wb = _u8(word_rows[k])[:(int(widths_all[k]) + 7) // 8]
            round_len[j, jx] = int(wb.size)
            word_blobs.append(wb.tobytes())
            ob = _u8(obs_rows[k])
            obs_len[j, jx] = int(ob.size)
            obs_blobs.append(ob.astype(np.int8).tobytes())

    sector_ints = [int(v) for v in stream["sector_coordinates"]]
    sec_w = max(((v.bit_length() + 7) // 8 for v in sector_ints), default=1) if n else 1
    sector_b = np.zeros((m1, sec_w), np.uint8)
    c_off = np.asarray(stream["controller_offsets"], np.int64)
    ctrl_flat = np.asarray(stream["controller_bits"], np.int8)
    ctrl_width = int(np.diff(c_off).max()) if n else 1
    ctrl_bits = np.full((m1, max(ctrl_width, 1)), -1, np.int8)
    samples_arr = np.zeros((m1, num_sampled), np.int8)
    proposal_hex = np.zeros(m1, dtype="U64")
    weight_n_hex = np.zeros(m1, dtype="U40")
    weight_d_hex = np.zeros(m1, dtype="U40")
    sci_m = np.zeros(m1, np.float64)
    sci_e = np.zeros(m1, np.int64)
    contra = np.zeros(m1, np.int64)
    for j in range(n):
        sector_b[j] = np.frombuffer(sector_ints[j].to_bytes(sec_w, "little"), np.uint8)
        lo, hi = int(c_off[j]), int(c_off[j + 1])
        ctrl_bits[j, :hi - lo] = ctrl_flat[lo:hi]
        samples_arr[j] = _u8(samples_rows[j]).astype(np.int8)
        prop = int(prop_ints[j])
        proposal_hex[j] = hex(prop) if prop != 0 else ""
        weight_n_hex[j] = hex(int(wn_ints[j]))
        weight_d_hex[j] = hex(int(wd_ints[j]))
        sci_m[j], sci_e[j] = float(sci_m_all[j]), int(sci_e_all[j])
        contra[j] = int(contra_all[j])

    arr = {
        "k_noise": (n_off[1:] - n_off[:-1]).astype(np.int32),
        "noise_selected_flat": noise_flat if noise_flat.size else np.zeros(0, np.int64),
        "noise_selected_off": n_off,
        "round_kind": round_kind[:n] if n else round_kind,
        "round_drawn": round_drawn[:n] if n else round_drawn,
        "round_word_bits": round_bits[:n] if n else round_bits,
        "round_word_len": round_len[:n] if n else round_len,
        "round_word_bytes": np.frombuffer(b"".join(word_blobs), np.uint8) if word_blobs else np.zeros(0, np.uint8),
        "round_obs_len": obs_len[:n] if n else obs_len,
        "round_obs_bytes": np.frombuffer(b"".join(obs_blobs), np.int8) if obs_blobs else np.zeros(0, np.int8),
        "sector_bytes": sector_b[:n] if n else sector_b,
        "controller_bits": ctrl_bits[:n] if n else ctrl_bits,
        "samples": samples_arr[:n] if n else samples_arr,
        "contradictions": contra[:n] if n else contra,
        "proposal_denominator_hex": proposal_hex[:n] if n else proposal_hex,
        "weight_n_hex": weight_n_hex[:n] if n else weight_n_hex,
        "weight_d_hex": weight_d_hex[:n] if n else weight_d_hex,
        "weight_sci_mantissa": sci_m[:n] if n else sci_m,
        "weight_sci_exponent": sci_e[:n] if n else sci_e,
    }
    return arr, R


# =====================================================================================
# CLI and pre-checks (no GPU touched)
# =====================================================================================
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m route2production_gpu.seam.bench_twopass_fullgpu",
                                 description="route 2 T-block GPU whole-chain production bench (one invocation = one wave)")
    ap.add_argument("--seed", type=int, required=True,
                    help="the Philox seed (the single source; setting R2P_SEED in the env is refused)")
    ap.add_argument("--n-total", dest="n_total", type=int, required=True, help="shots of this wave")
    ap.add_argument("--chunk", type=int, required=True, help="shots per chunk (the A-layer shots_per_chunk)")
    ap.add_argument("--production-out", dest="production_out", required=True,
                    help="this instance's private output directory (must not exist or be empty)")
    ap.add_argument("--store", choices=tuple(D.STORE_MODES), default=D.STORE_DEFAULT,
                    help="reduced = write only wave_reduced.npz; full = also write the complete chunks and run settle")
    return ap.parse_args(argv)


def check_seed(seed: int) -> int:
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"the seed must be non-negative, got {seed}")
    return seed


def refuse_nonempty(prod_root: Path) -> None:
    """--production-out must not exist or be an empty directory (instance-exclusive; no resume, no append)."""
    if prod_root.exists():
        if not prod_root.is_dir():
            raise FileExistsError(f"--production-out {prod_root} exists and is not a directory")
        left = sorted(p.name for p in prod_root.iterdir())
        if left:
            raise FileExistsError(f"--production-out {prod_root} is non-empty ({left[:5]}{' ...' if len(left) > 5 else ''});"
                                  "rerun in a new directory; never overwrite, never append")


def _gate_fail_line(seed, detail: str) -> str:
    return json.dumps({"kind": "magna_gpu.gate_file", "version": 1, "gate": "bench_twopass_fullgpu",
                       "pass": False, "n": 0, "seed": seed, "decodeBackend": "gpu",
                       "seamDecode": D.SEAM_DECODE_VERSION, "detail": detail}, ensure_ascii=False)


# =====================================================================================
# Main flow
# =====================================================================================
def main(argv=None) -> int:
    _paths.ensure_deps()
    args = parse_args(argv)
    try:
        renv = runtime_env()            # R2P_SEED set -> RuntimeEnvError (its value is never read)
        seed = check_seed(args.seed)
        if args.n_total <= 0 or args.chunk <= 0:
            raise ValueError(f"--n-total {args.n_total} / --chunk {args.chunk} must be positive")
        prod_root = Path(args.production_out).resolve()
        refuse_nonempty(prod_root)
    except (RuntimeEnvError, ValueError, FileExistsError) as e:
        print(f"refused: {e}", file=sys.stderr, flush=True)
        print(_gate_fail_line(args.seed, str(e)), flush=True)
        return 2
    verbose = _LEVELS[renv.log_level] <= _LEVELS["INFO"]
    store_full = args.store == "full"

    # the patched magna core must precede any import magna (including the lazy import inside run.route2_magna)
    from route2production_gpu.sampler import magna_core
    magna_core.load_magna()
    from route2production_gpu.seam.gpu_driver import engine_cache
    engine_cache.set_cache_root(engine_cache_dir(renv))

    # A-layer (core) and B-layer identity: computed before the run; code/assets as of start time
    from route2production_gpu.campaign import identity as _ident
    algo_core = _ident.algo_core_identity(int(args.chunk))

    prod_root.mkdir(parents=True, exist_ok=True)
    work_dir = prod_root / D.WORK_SUBDIR
    work_dir.mkdir()
    chunks_dir = prod_root / D.CHUNKS_SUBDIR
    if store_full:
        chunks_dir.mkdir()

    from route2production_gpu.sampler.bc_capture_contract import check_batch, check_stream
    from route2production_gpu.seam import bench_store as BS
    from route2production_gpu.seam import bench_tasks as bt
    from run.route2_magna import Route2AlignmentError, Route2Bundle

    seam_info = None
    dec_rows_stat = {"rows": 0, "ok": 0, "conv": 0, "iters_sum": 0, "iters_max": 0}

    P = bt.build_params(seed=D.TASK_SEED)
    b = Route2Bundle(P)
    nr = b.nring

    # ---- decode seam: the dedicated decode thread T (construction + warmup + every decode on that thread) ----
    from route2production_gpu.seam.decode_seam import (SEAM_DECODE_VERSION as SEAM_V, GpuDecodeBackend,
                                                       SeamDecodeError)

    def _seam_boot():
        if SEAM_V != D.SEAM_DECODE_VERSION:
            raise _SeamFail(f"seam version mismatch: backend v{SEAM_V} != pipeline v{D.SEAM_DECODE_VERSION}"
                            "(breaking seam changes must bump both sides in lockstep)")
        try:
            s = GpuDecodeBackend(dem_sha256=b.info()["dem_lprime_sha256"])
            return s, s.handshake()
        except SeamDecodeError as e:
            raise _SeamFail(f"decode-backend=gpu construction failed: {e}") from None

    boot_box: dict = {}
    boot_done = threading.Event()
    decode_q: queue.Queue = queue.Queue()

    def _decode_thread() -> None:
        try:
            s, si = _seam_boot()
        except BaseException as e:  # noqa: BLE001  goes into the box; the main thread re-raises loudly
            boot_box["exc"] = e
            boot_done.set()
            return
        boot_box["seam"], boot_box["info"] = s, si
        boot_done.set()
        while True:
            item = decode_q.get()
            if item is None:
                return
            fut, pa = item
            try:
                fut.set_result(_phase_b(pa))
            except BaseException as e:  # noqa: BLE001  goes into the future; the main thread re-raises
                fut.set_exception(e)

    decode_th = threading.Thread(target=_decode_thread, name="magna-decode-T", daemon=True)
    decode_th.start()
    boot_done.wait()
    if "exc" in boot_box:
        decode_th.join()
        e = boot_box["exc"]
        if isinstance(e, _SeamFail):
            print(e.detail, file=sys.stderr, flush=True)
            print(_gate_fail_line(seed, e.detail), flush=True)
            return 2
        raise e
    seam = boot_box["seam"]
    seam_info = boot_box["info"]

    import torch
    torch.set_num_threads(D.TORCH_NUM_THREADS)

    ps = np.load(relay_asset(D.ASSET_PRESCREEN))
    det_rec = (ps["det_rec"] & 1).astype(np.uint8)
    acc_idx = ps["acc_idx"]
    zero = (0,) * (2 * nr)
    cb_calls = {"n": 0}

    def _no_cb(bits, config):
        """The batched entry (capture_many_supplied) does not call back into the Python controller; a call is recorded and loudly reported after the batch."""
        cb_calls["n"] += 1
        return zero

    def _assert_no_cb(where: str) -> None:
        if cb_calls["n"]:
            raise Route2AlignmentError(f"{where}: the batched entry unexpectedly called the Python controller {cb_calls['n']} times")

    t0 = time.perf_counter()
    comp_cheap, comp_formal = bt.build_twopass_tasks(b, _no_cb, _no_cb)
    h_cheap = comp_cheap._execution.handle
    h_formal = comp_formal._execution.handle
    from magna import _native
    build_s = time.perf_counter() - t0

    with np.load(relay_asset(D.ASSET_SCHEDULE), allow_pickle=False) as _zt:
        tnorm_c, tnorm_p = [int(v) for v in _zt["tnorm"]], int(_zt["tnorm_power"])
    if any(int(v) for v in tnorm_c[1:]):
        raise Route2AlignmentError("tnorm has an imaginary part (c1..c3 != 0) - value reconstruction convention not covered")
    tnorm_val = float(np.ldexp(float(tnorm_c[0]), int(tnorm_p)))

    reducer = BS.WaveReducer(min_layer=int(P["min_layer"]))
    timing_rows: list[dict] = []

    from route2production_gpu.seam._fullgpu_inproc import InprocEngine
    eng = InprocEngine(graphs=cuda_graphs_enabled(renv))
    child_spawn_s = time.perf_counter() - t0

    n_chunks = (args.n_total + args.chunk - 1) // args.chunk
    seg = {k: 0.0 for k in ("pass1", "correction", "decode", "pass3", "transfer",
                            "query", "settlement", "pass1_host_diff", "derive_check")}
    segw = {k: 0.0 for k in ("correction", "decode", "pass3", "transfer")}
    segw["dthread_idle_s"] = 0.0      # the key must be fixed before the loop (the T-side _phase_b iterates the segw key set)
    counts = {"shots": 0, "candidates": 0, "accepted": 0, "leaky_candidates": 0,
              "leak_violations": 0, "replaced_lanes": 0, "settle_mismatch": 0,
              "derive_mismatch_bitwise": 0, "derive_mismatch_tol": 0}
    chunk_aggs = []
    last_eval_names = None

    def _apply_phase_inc(ph: dict) -> None:
        for k, v in ph.get("seg_inc", {}).items():
            seg[k] += v
        for k, v in ph.get("segw_inc", {}).items():
            segw[k] += v
        for k, v in ph.get("cnt_inc", {}).items():
            counts[k] += v
        ds = ph.get("dec_stat")
        if ds is not None:
            for k in ("rows", "ok", "conv", "iters_sum"):
                dec_rows_stat[k] += ds[k]
            dec_rows_stat["iters_max"] = max(dec_rows_stat["iters_max"], ds["iters_max"])

    # ---- first-chunk background host differential: poll at the top of each iteration + join for the final verdict at the end (a hard gate on every run, merely deferred) ----
    hostdiff_boxes: list[tuple[dict, object]] = []

    def _hd_judge(box: dict, tag) -> None:
        if box["err"] is not None:
            raise RuntimeError(f"chunk {tag}: pass1 host differential background computation failed: {box['err']}")
        if box["mismatch"]:
            raise Route2AlignmentError(f"chunk {tag}: pass1v2 kernel<->host differential failed {box['mismatch']}")

    def _poll_hostdiff() -> None:
        for item in list(hostdiff_boxes):
            if item[0]["done"].is_set():
                _hd_judge(*item)
                hostdiff_boxes.remove(item)

    def _drain_hostdiff() -> None:
        while hostdiff_boxes:
            box, tg = hostdiff_boxes[0]
            box["done"].wait()
            _hd_judge(box, tg)
            hostdiff_boxes.pop(0)

    def _phase_a(gid0: int, k_i: int, tag) -> dict:
        """Phase A (main thread): PASS1 light kernel + batched correction pass + leakage gate. Increments return via *_inc; the main thread books them."""
        pa: dict = {"gid0": gid0, "k_i": k_i, "tag": tag,
                    "meta": {"chunk": tag, "shots": k_i, "seed": seed, "gid0": gid0, "v": 2},
                    "seg_inc": {k: 0.0 for k in seg}, "segw_inc": {k: 0.0 for k in segw},
                    "cnt_inc": {"candidates": 0, "leaky_candidates": 0, "leak_violations": 0}}
        seg_inc, segw_inc, cnt_inc = pa["seg_inc"], pa["segw_inc"], pa["cnt_inc"]
        pa["t0_wall"], pa["t0_cpu"] = time.perf_counter(), time.process_time()

        # ---- 1. pass-1 kernel (gid0 == 0 carries the background host differential)
        z1, rep1, box = eng.pass1(seed, gid0, k_i, D.PASS1_HOSTDIFF_CHUNK0 and gid0 == 0)
        seg_inc["pass1"] += rep1["kernel_s"]
        if box is not None:
            hostdiff_boxes.append((box, tag))
        actions = z1["actions"]
        n_fires = z1["n_fires"]
        syns = np.unpackbits(z1["syndrome"].view(np.uint8).reshape(k_i, -1),
                             axis=1, bitorder="little")[:, :D.NSYN]
        accept_model = z1["accept"].astype(bool)
        sectors = z1["sector"]

        def draw_of(i):
            return tuple(int(v) for v in actions[i][: int(n_fires[i])])

        # ---- 2. batched correction pass (candidates = model-accepted union syndrome support in the leakage space)
        syn193 = syns[:, :193]
        nonleak193 = np.ones(193, bool)
        nonleak193[LEAK_BITS[LEAK_BITS < 193]] = False
        support_in_leak = syn193.any(axis=1) & ~syn193[:, nonleak193].any(axis=1)
        candidate = accept_model | support_in_leak
        d_true: dict[int, np.ndarray] = {}
        leaky = np.zeros(k_i, np.int32)
        tc, tw = time.process_time(), time.perf_counter()
        seam_fmt = None
        cand_idx = [int(v) for v in np.flatnonzero(candidate)]
        if cand_idx:
            offs = [0]
            flat: list[int] = []
            for i in cand_idx:
                flat.extend(draw_of(i))
                offs.append(len(flat))
            batch = _native.sample_file_execution_capture_many_supplied(
                h_cheap, seed,
                np.asarray([gid0 + i for i in cand_idx], "<u8").tobytes(),
                np.asarray(offs, "<i8").tobytes(),
                np.asarray(flat, "<i8").tobytes() if flat else b"", None, True)
            _assert_no_cb(f"chunk {tag} correction pass")
            try:
                check_batch(batch, len(cand_idx), source=f"chunk {tag} correction pass")
            except ValueError as e:
                raise Route2AlignmentError(str(e)) from None
            seam_fmt = str(batch["format"])
            seam_samples = batch["samples"]
            for row, i in enumerate(cand_idx):
                s = np.frombuffer(seam_samples[row], np.int8)
                if s.size != b.num_sampled:
                    raise Route2AlignmentError(
                        f"chunk {tag} shot {gid0 + i}: batch-stream samples width {s.size} != sampled records {b.num_sampled}")
                d = ((b.det_rec @ s.astype(np.int32)) % 2).astype(np.uint8)
                leak = d ^ syns[i]
                bad = np.nonzero(leak & ~LEAK_MASK)[0]
                if len(bad):
                    cnt_inc["leak_violations"] += 1
                    raise Route2AlignmentError(f"chunk {tag} shot {gid0 + i}: leakage out of range {bad[:8].tolist()}")
                if not leak.any() and (not bool(d[acc_idx].any())) != bool(accept_model[i]):
                    raise Route2AlignmentError(f"chunk {tag} shot {gid0 + i}: leak=0 but the acceptance verdict disagrees")
                d_true[i] = d
                leaky[i] = int(leak.sum())
        seg_inc["correction"] += time.process_time() - tc
        segw_inc["correction"] += time.perf_counter() - tw
        if verbose:
            print(f"CORR-SEAM {tag} format={seam_fmt} candidates={int(candidate.sum())} "
                  f"wall={time.perf_counter() - tw:.3f}s", flush=True)
        acc_list = [i for i in range(k_i) if i in d_true and not d_true[i][acc_idx].any()]
        cnt_inc["candidates"] += int(candidate.sum())
        cnt_inc["leaky_candidates"] += int((leaky > 0).sum())
        pa.update(syns=syns, sectors=sectors, d_true=d_true, leaky=leaky, acc_list=acc_list,
                  candidate=candidate, draw_of=draw_of)
        return pa

    def _phase_b(pa: dict) -> dict:
        """Phase B (decode thread T): decode_batch(dets (B,1103) u8) -> the 20-bit absolute frame + per-shot flags.
        Per-shot non-convergence/decode_ok=False is a legal output and is fed to pass3 as-is. Timing = wall clock (sync included)."""
        pb: dict = {"frames": [], "chunk_dec": None, "dets_batch": None, "n_cap_hit": 0,
                    "seg_inc": {k: 0.0 for k in seg}, "segw_inc": {k: 0.0 for k in segw}}
        acc_list = pa["acc_list"]
        if acc_list:
            dets_batch = np.stack([pa["d_true"][i] for i in acc_list])
            tw = time.perf_counter()
            outd = seam.decode_batch(dets_batch)
            pb["n_cap_hit"] = int(seam.last_n_cap_hit)   # read on the same thread right after (decode_seam note)
            pb["seg_inc"]["decode"] += time.perf_counter() - tw
            pb["frames"] = [outd["predicted"][j] for j in range(len(acc_list))]
            it_ = np.asarray(outd["iterations"], np.int64)
            pb["dec_stat"] = {"rows": int(len(acc_list)),
                              "ok": int(np.asarray(outd["decode_ok"], bool).sum()),
                              "conv": int(np.asarray(outd["converged"], bool).sum()),
                              "iters_sum": int(it_.sum()), "iters_max": int(it_.max())}
            pb["segw_inc"]["decode"] += time.perf_counter() - tw
            pb["chunk_dec"] = outd
            pb["dets_batch"] = dets_batch
        return pb

    def _phase_c(pa: dict, pb: dict, seg0: dict, segw0: dict) -> None:
        """Phase C (main thread): pass3 + gates + stream repack + EVAL + derive + chunk assembly/serialization/persistence."""
        nonlocal last_eval_names
        gid0, k_i, tag = pa["gid0"], pa["k_i"], pa["tag"]
        payload_meta = pa["meta"]
        draw_of, sectors, d_true = pa["draw_of"], pa["sectors"], pa["d_true"]
        acc_list, candidate, leaky, syns = pa["acc_list"], pa["candidate"], pa["leaky"], pa["syns"]
        tw_all, tc_all = pa["t0_wall"], pa["t0_cpu"]
        frames, chunk_dec, dets_batch = pb["frames"], pb["chunk_dec"], pb["dets_batch"]

        # ---- 4. batched pass3 + the five gates (an empty accepted set makes no native calls, like the source per-shot branch's empty loop)
        tc, tw = time.process_time(), time.perf_counter()
        pass3_stream = None
        recs_acc: list[np.ndarray] = []
        if acc_list:
            frames_mat = np.asarray(
                [tuple(int(v) for j in range(nr) for v in (f[nr + j], f[j])) for f in frames], np.uint8)
            p3_offs, p3_flat = [0], []
            for i in acc_list:
                p3_flat.extend(draw_of(i))
                p3_offs.append(len(p3_flat))
            stream = _native.sample_file_execution_capture_many_supplied(
                h_formal, seed,
                np.asarray([gid0 + i for i in acc_list], "<u8").tobytes(),
                np.asarray(p3_offs, "<i8").tobytes(),
                np.asarray(p3_flat, "<i8").tobytes() if p3_flat else b"",
                frames_mat.tobytes(), True)
            _assert_no_cb(f"chunk {tag} pass3")
            check_stream(stream, source=f"chunk {tag} pass3")
            _pass3_batch_gates(gid0, acc_list, stream, frames_mat,
                               np.asarray(p3_offs, np.int64), np.asarray(p3_flat, np.int64),
                               np.stack([d_true[i] for i in acc_list]).astype(np.uint8),
                               sectors, Route2AlignmentError)
            recs_acc = [_u8(row).astype(np.int8) & 1 for row in stream["samples"]]
            pass3_stream = stream
        # samples->detector recomputation gate (batched); chunk 0 double-runs against the per-shot matmul
        if recs_acc:
            if not _PASS3_GATE_SELFCHECKED:
                _pass3_gate_selfcheck(Route2AlignmentError)
            dets_want = np.stack([d_true[i] for i in acc_list]).astype(np.uint8)
            got = _pass3_recompute_batched(det_rec, np.stack(recs_acc))
            ok_rows = (got == dets_want).all(axis=1)
            if D.PASS3_GATE_VERIFY_ALL or tag == 0:
                ref = _pass3_gate_per_shot(det_rec, recs_acc, dets_want)
                if not np.array_equal(ok_rows, ref):
                    raise Route2AlignmentError(
                        f"chunk {tag}: pass3 trajectory gate batched<->per-shot matmul cross-check inconsistent (implementation regression)")
            if not bool(ok_rows.all()):
                bad = int(np.flatnonzero(~_pass3_gate_per_shot(det_rec, recs_acc, dets_want))[0])
                raise Route2AlignmentError(
                    f"pass3 shot {gid0 + acc_list[bad]}: samples-recomputed detectors != the correction-pass truth")
        seg["pass3"] += time.process_time() - tc
        segw["pass3"] += time.perf_counter() - tw
        n_acc = int(pass3_stream["count"]) if pass3_stream is not None else 0
        counts["accepted"] += n_acc
        if pass3_stream is not None and verbose:
            print(f"PASS3-SEAM {tag} format={pass3_stream['format']} accepted={n_acc} "
                  f"wall={time.perf_counter() - tw:.3f}s", flush=True)

        # ---- 5. transfer: stream-array repack (in-memory transfer to EVAL)
        tc, tw = time.process_time(), time.perf_counter()
        if pass3_stream is not None:
            stream_arr, _R = _pass3_stream_arrays_from_batch(pass3_stream, b.num_sampled)
        else:
            stream_arr, _R = bt.empty_stream_arrays(b.num_sampled)
        payload = {"__meta__": np.array(json.dumps(payload_meta))}
        payload.update(stream_arr)
        seg["transfer"] += time.process_time() - tc
        segw["transfer"] += time.perf_counter() - tw

        # ---- 6. EVAL: engine 13 queries + device settlement (segmented prep/eval/settle/write)
        ze, rep2 = eng.eval(payload)
        del payload
        seg["query"] += float(rep2["eval_s"])
        seg["settlement"] += float(rep2["settle_s"])
        seg["transfer"] += float(rep2["prep_s"]) + float(rep2["write_s"])
        if rep2["settle_diff_mismatch"]:
            counts["settle_mismatch"] += len(rep2["settle_diff_mismatch"])
            raise Route2AlignmentError(
                f"chunk {tag}: settle device<->host differential failed {rep2['settle_diff_mismatch'][:5]}")
        counts["replaced_lanes"] += rep2["replaced_lanes"]
        final = ze["final"]
        agg = ze["agg_dev"]
        last_eval_names = ze["names"]

        # ---- 7. derive cross-check (exact rational)
        tc = time.process_time()
        vals_host = np.zeros((n_acc, 25), np.float64)
        h = np.ldexp(final[12, 0].astype(np.float64), final[12, 4])
        for j in range(n_acc):
            if h[j] == 0.0:
                continue
            acc_v = np.ldexp(float(final[0, 0, j]), int(final[0, 4, j])) / h[j]
            vals_host[j, 0] = acc_v
            vals_host[j, 1] = np.ldexp(float(final[1, 0, j]),
                                       int(final[1, 4, j]) + int(rep2["fid_shift"])) / h[j]
            for r in range(10):
                vals_host[j, 2 + r] = np.ldexp(float(final[2 + r, 0, j]), int(final[2 + r, 4, j])) / h[j]
            vals_host[j, 12] = 1.0 if acc_v != 0.0 else 0.0
            for r in range(10):
                vals_host[j, 13 + r] = (acc_v - vals_host[j, 2 + r]) / 2.0
            vals_host[j, 23] = 1.0
        n_bw = 0
        n_tol = 0
        for j in range(n_acc):
            sci_m = float(stream_arr["weight_sci_mantissa"][j])
            prepared = (sci_m, int(stream_arr["weight_sci_exponent"][j])) if sci_m != 0.0 else None
            prop_s = str(stream_arr["proposal_denominator_hex"][j])
            prop = int(prop_s, 16) if prop_s else None
            d = bt.derive_contribution(
                bt.XScalar(tuple(int(v) for v in final[0, :4, j]), int(final[0, 4, j])),
                bt.XScalar(tuple(int(v) for v in final[1, :4, j]), int(final[1, 4, j])),
                [bt.XScalar(tuple(int(v) for v in final[2 + r, :4, j]), int(final[2 + r, 4, j]))
                 for r in range(nr)],
                bt.XScalar(tuple(int(v) for v in final[12, :4, j]), int(final[12, 4, j])),
                bt.XScalar(tuple(tnorm_c), int(tnorm_p)),
                int(str(stream_arr["weight_n_hex"][j]), 16),
                int(str(stream_arr["weight_d_hex"][j]), 16),
                prepared, prop)
            if d["acceptance"] != 1.0:
                raise Route2AlignmentError(f"accepted shot #{j}: engine acceptance={d['acceptance']} != 1.0")
            pairs = [(0, d["acceptance"])] + [(2 + r, d["moments"][r]) for r in range(nr)]
            for col, prod in pairs:
                if prod is None:
                    n_tol += 1
                    continue
                dev = float(vals_host[j, col])
                if dev == prod:
                    continue
                rel = abs(dev - prod) / max(abs(prod), 1e-300)
                if rel <= 1e-12:
                    n_tol += 1
                else:
                    raise Route2AlignmentError(
                        f"chunk {tag} shot {j} col {col}: device {dev!r} vs production {prod!r} rel {rel:.3e}")
            for r in range(nr):
                fr = (1.0 - d["moments"][r]) / 2.0
                dev = float(vals_host[j, 13 + r])
                if dev != fr and abs(dev - fr) > 1e-12 * max(abs(fr), 1e-300):
                    raise Route2AlignmentError(f"chunk {tag} shot {j} ring{r}: device {dev!r} vs production {fr!r}")
        counts["derive_mismatch_bitwise"] += n_bw
        counts["derive_mismatch_tol"] += n_tol
        seg["derive_check"] += time.process_time() - tc

        # ---- 8. chunk assembly -> in-memory serialization + chunk_digest -> (full) write file -> wave-file accumulation (with this chunk's cap-hit count)
        arr = BS.assemble_chunk(tag, k_i, b.layer, syns, acc_list, d_true, chunk_dec or {}, vals_host,
                                tnorm_val, nr, D.NSYN, dets_ready=dets_batch,
                                min_layer=int(P["min_layer"]))
        data, cdigest = BS.serialize_chunk(arr)
        BS.check_chunk_invariants(arr, int(P["min_layer"]), tag)
        if store_full:
            BS.write_bytes_atomic(BS.chunk_path(chunks_dir, tag), data)
        reducer.add(tag, arr, cdigest, n_cap_hit=int(pb.get("n_cap_hit", 0)))
        del data
        chain_keys_ = ("pass1", "correction", "pass3", "transfer", "query", "settlement")
        timing_rows.append({
            "chunk": tag, "n": k_i, "decoded": n_acc, "unique": n_acc,
            "wall_s": round(time.perf_counter() - tw_all, 3),
            "cpu_s": round(time.process_time() - tc_all, 3), "pid": os.getpid(),
            "row_hits": 0, "row_misses": n_acc, "sector_hits": 0, "sector_misses": 42 * n_acc,
            "accepted": n_acc, "relay_cpu_s": round(segw["decode"] - segw0["decode"], 4),
            "soft_cpu_s": 0.0,
            "magna_cpu_s": round(sum(seg[k] - seg0[k] for k in chain_keys_), 4),
            "maxrss_mb": 0})
        chunk_aggs.append(agg)
        counts["shots"] += k_i
        if verbose:
            print(f"[chunk {tag}] {k_i} shots, cand {int(candidate.sum())}, acc {n_acc}, "
                  f"leaky {int((leaky > 0).sum())}, settle {rep2['settle_kernel_s'] * 1e3:.2f} ms, "
                  f"cap_hit {int(pb.get('n_cap_hit', 0))}, chunk_digest {cdigest}", flush=True)

    def _run_chunks(plans: list) -> None:
        """Source _run_b_chunks_dthread (CHAIN_OVERLAP off): phase B always on T, phases A/C on the main thread;
        for i == 0, B(1) is submitted only after C(0) completes (avoiding the first-EVAL graph-capture window)."""
        def _submit(pa: dict):
            fut = Future()
            decode_q.put((fut, pa))
            return fut

        pa = _phase_a(*plans[0])
        fut = _submit(pa)
        pa_next = _phase_a(*plans[1]) if len(plans) > 1 else None
        iter_t0 = iter_c0 = None
        for i in range(len(plans)):
            _poll_hostdiff()
            if i > 0:
                pa["t0_wall"], pa["t0_cpu"] = iter_t0, iter_c0
            tw = time.perf_counter()
            pb = fut.result()
            idle_t = time.perf_counter() - tw
            seg0, segw0 = dict(seg), dict(segw)
            _apply_phase_inc(pa)
            _apply_phase_inc(pb)
            segw["dthread_idle_s"] += idle_t
            fut = None
            if i > 0 and i + 1 < len(plans):
                fut = _submit(pa_next)
            _phase_c(pa, pb, seg0, segw0)
            if i == 0 and i + 1 < len(plans):
                fut = _submit(pa_next)
            iter_t0, iter_c0 = time.perf_counter(), time.process_time()
            pa = pa_next
            pa_next = _phase_a(*plans[i + 2]) if i + 2 < len(plans) else None

    plans = [(ci * args.chunk, min(args.chunk, args.n_total - ci * args.chunk), ci) for ci in range(n_chunks)]
    try:
        _run_chunks(plans)
    finally:
        decode_q.put(None)
        decode_th.join()
    _drain_hostdiff()

    # ---- closeout: manifest + timing.jsonl + (full) settle -> result file -> wave file (written last) ----
    build_fp = _ident.build_fingerprint()
    build_fp["magna_core"] = magna_core.build_fingerprint_part()
    man = {
        "params": {"route": D.CIRCUIT_ROUTE, "state": D.CIRCUIT_STATE, "l": D.CIRCUIT_L, "p": D.CIRCUIT_P,
                   "p_init": D.CIRCUIT_P_INIT, "rounds": D.CIRCUIT_ROUNDS, "min_layer": int(P["min_layer"]),
                   "shots": int(counts["shots"]), "chunk": int(args.chunk), "seed": int(seed),
                   # recorded verbatim in the shipped production manifests (data/route2/tau/rollup_full/)
                   "relay_params_status": "final: seven-parameter finalization (2026-10-25)"
                                          "; B arm = GPU batch decoding (SEAM_DECODE v1; relay-gpu population statistics; per-shot bitwise equivalence not required)",
                   "aug_c_status": "c = 2.4",
                   "decode_backend": "gpu",
                   "sampler": "philox-gpu (new-sampler-version; statistics-gate-endorsed: GATES gate 2 full-chain variants)",
                   "store": args.store},
        "circuit": b.info(),
        "identity": {"algo_core": algo_core, "build": build_fp},
        "runtime_env": renv.record(),
        "seam_decode": seam_info,
        "semantics": "fail_prob = tnorm*acc - tgt (the exact per-shot conditional failure probability, slot value / history convention);"
                     "soft-filter fields = decode-arm outputs (the GPU arm's iterations use the megakernel counting convention, declared);"
                     "first_layer = the minimal layer of fired detectors (candidates use the correction-pass truth, non-candidates the model syndrome)",
    }
    (prod_root / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    (prod_root / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in timing_rows), encoding="utf-8")
    prod_summary = {"dir": str(prod_root), "store": args.store, "chunks": len(timing_rows)}
    if store_full:
        from run import settle as _settle
        summ = _settle.write_summary(prod_root)
        row3 = summ["windows"][str(int(P["min_layer"]))]
        prod_summary.update({"N": summ["N"], "hard_keep": row3["hard_keep"],
                             "hard_retention": round(row3["hard_retention"], 5),
                             "fail_prob_no_filter": row3["fail_prob"]["no_gap_filter"]["err"],
                             "timing": summ["timing"] is not None})

    # ---- cross-chunk deterministic Chan merge ----
    names = [str(v) for v in last_eval_names] if last_eval_names is not None else []
    total_agg = {}
    for q, name in enumerate(names):
        cnt = mean = m2 = 0.0
        for agg in chunk_aggs:
            c2, m2b, s2 = float(agg[q, 0]), float(agg[q, 1]), float(agg[q, 2])
            if c2 == 0.0:
                continue
            if cnt == 0.0:
                cnt, mean, m2 = c2, m2b, s2
            else:
                delta = m2b - mean
                total = cnt + c2
                mean += delta * c2 / total
                m2 += s2 + delta * delta * cnt * c2 / total
                cnt = total
        total_agg[name] = (cnt, mean, m2)

    per = {k: (v / max(counts["shots"], 1)) * 1e3 for k, v in seg.items()}
    chain_keys = ("pass1", "correction", "pass3", "transfer", "query", "settlement")
    chain = sum(seg[k] for k in chain_keys) / max(counts["shots"], 1) * 1e3
    gate_ok = (counts["leak_violations"] == 0 and counts["settle_mismatch"] == 0
               and counts["shots"] == args.n_total and reducer.n_shots == args.n_total)
    result = {
        "gate": "bench_twopass_fullgpu", "pass": bool(gate_ok),
        "n_total": counts["shots"], "accepted": counts["accepted"], "candidates": counts["candidates"],
        "leaky_candidates": counts["leaky_candidates"], "leak_violations": counts["leak_violations"],
        "replaced_lanes": counts["replaced_lanes"], "derive_tol_count": counts["derive_mismatch_tol"],
        "perShotMs": {k: round(v, 4) for k, v in per.items()},
        "perShotWallMs": {k: round(v / max(counts["shots"], 1) * 1e3, 4) for k, v in segw.items()},
        "chainPerShotMs": round(chain, 4),
        "chainBasis": "pass1+correction+pass3+transfer+query+settlement (excluding decode and the gate-check segments pass1HostDiff/deriveCheck)",
        "stats": {"enabled": False},
        "settle_totals": {k: [round(float(x), 6) for x in v] for k, v in total_agg.items()},
        "task_build_s": round(build_s, 2), "child_spawn_s": round(child_spawn_s, 2),
        "decodeBackend": "gpu", "seamDecode": seam_info if seam_info is not None else D.SEAM_DECODE_VERSION,
        "decode_rows": dec_rows_stat, "decodeTimingBasis": "wall(gpu,sync)",
        "production": prod_summary,
    }
    np.savez_compressed(work_dir / "result.npz", __result__=np.array(json.dumps(result)),
                        agg_total=np.array([[total_agg[nm][c] for c in range(3)] for nm in names]),
                        names=np.array(names))
    wsum = reducer.write(prod_root / D.WAVE_REDUCED_NAME)       # the wave file is written last: its existence = wave-file complete
    print(json.dumps(result, ensure_ascii=False)[:2000], flush=True)
    per_shot_display = {"pass1": per["pass1"], "decode": per["decode"], "pass3": per["pass3"],
                        "query": per["query"], "settlement": per["settlement"],
                        "transfer": per["transfer"], "correction": per["correction"],
                        "deriveCheck": per["derive_check"], "pass1HostDiff": per["pass1_host_diff"]}
    gate_line = {"kind": "magna_gpu.gate_file", "version": 1, "gate": "bench_twopass_fullgpu",
                 "pass": bool(gate_ok), "n": counts["shots"], "seed": seed, "decodeBackend": "gpu",
                 "accepted": counts["accepted"], "candidates": counts["candidates"],
                 "perShotMs": {k: round(v, 4) for k, v in per_shot_display.items()},
                 "chainPerShotMs": round(chain, 4), "stats": None,
                 "equivalence": {"leakViolations": counts["leak_violations"],
                                 "settleMismatch": counts["settle_mismatch"],
                                 "replacedLanes": counts["replaced_lanes"],
                                 "deriveTolCount": counts["derive_mismatch_tol"],
                                 "pass1Diff": "chunk0 kernel<->host bitwise (hard gate)"},
                 "store": args.store, "waveReduced": {k: wsum[k] for k in ("n_shots", "n_accepted",
                                                                            "n_chunks", "n_rows",
                                                                            "n_cap_hit")},
                 "artifact": f"{D.WORK_SUBDIR}/result.npz"}
    print(json.dumps(gate_line, ensure_ascii=False), flush=True)
    print(f"[pass1v2 graph] replays={eng.K._graph_replays}", flush=True)
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
