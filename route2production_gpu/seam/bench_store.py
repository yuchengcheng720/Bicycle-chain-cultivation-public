# -*- coding: utf-8 -*-
"""Bench persistence: chunk assembly, the content digest chunk_digest, and the per-wave reduced file wave_reduced.npz.

Storage rules:
- every chunk records a **content digest** ``chunk_digest`` (per
  field in CHUNK_FIELDS order feed name, NUL, dtype.str, repr(shape), NUL, C-contiguous bytes, take the
  md5 hex; the field set must be exactly CHUNK_FIELDS). No md5 of the npz file bytes: the zip header carries the write time, irreproducible across runs.
- ``--store full`` writes the source-format ``np.savez`` (fields, insertion order, dtype verbatim as the source
  ``write_production_chunk``) atomically to ``chunks/chunk_{i:06d}.npz``, reloads after writing, recomputes
  chunk_digest, compares with the recorded value, and raises :class:`StoreInvariantError` on mismatch.
- both modes write ``wave_reduced.npz``: n_shots, n_accepted, chunk_ids, chunk_digest,
  first_layer_hist, hist_g_eff, hist_g_eff_aug, rows_* (including rows_chunk, rows_index),
  plus the scalar n_cap_hit (int64; this wave's total Relay cap-hit frozen shots; the chunk format
  does not carry it).
- before persisting, the three settle.py:447-466 checks are asserted: rejected shots have fail_prob and
  rings all 0, weight always 1, accepted == (first_layer > min_layer); violations raise :class:`StoreInvariantError` and nothing is written.

This module uses only numpy and the standard library; ``CHUNK_FIELDS``, ``pack_mask``, ``Route2AlignmentError``
are lazily imported from ``run.route2_magna`` / ``run.settle`` when used (the caller runs ``_paths.ensure_deps()`` first).
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import numpy as np

from route2production_gpu.config import defaults as D


class StoreInvariantError(ValueError):
    """A chunk violates the pre-write self-checks (settle semantics) or a histogram is out of range."""


# =====================================================================================
# Chunk assembly (source write_production_chunk without the disk write; value semantics, dtype, insertion order verbatim)
# =====================================================================================
def assemble_chunk(ci: int, k_i: int, layer: np.ndarray, syns: np.ndarray, acc_list: list[int],
                   d_true: dict, chunk_dec: dict, vals_host: np.ndarray, tnorm_val: float,
                   nr: int, nsyn: int, dets_ready: np.ndarray | None = None,
                   min_layer: int = D.CIRCUIT_MIN_LAYER) -> dict:
    """GPU-chain outputs of one chunk -> production-format field dict (exact dtype/packing semantics of
    route2_magna.CHUNK_FIELDS), with the source's five-invariant self-check inline (violation -> Route2AlignmentError).

    Value semantics (same source as the derive reconciliation section): fail_prob = acc*tnorm - tgt, ring_r = (acc - mom_r)/2;
    the soft-filter fields come from the decode arm outputs (float64->float32, iterations->int32). first_layer: candidate
    shots use the corrected full-truth d_true, non-candidates the pass1 model syndrome (differs from truth only in leakage bits, all in layers <= 3, so accepted <=> first_layer > 3).
    """
    from run.route2_magna import CHUNK_FIELDS, Route2AlignmentError  # noqa: PLC0415
    from run.settle import pack_mask                                 # noqa: PLC0415

    acc_pos = np.asarray(acc_list, int)
    accepted = np.zeros(k_i, bool)
    accepted[acc_pos] = True
    big = int(layer.max()) + 1
    d_all = syns.astype(bool)
    for i in d_true:
        d_all[i] = d_true[i] != 0
    fl = np.where(d_all, layer.astype(np.int32), np.int32(big)).min(axis=1)
    n_acc = len(acc_pos)
    fail_v = np.zeros(k_i, np.float64)
    rings = np.zeros((k_i, nr), np.float64)
    if n_acc:
        acc_v = vals_host[:n_acc, 0]
        tgt_v = vals_host[:n_acc, 1]
        fail_v[acc_pos] = acc_v * tnorm_val - tgt_v
        rings[acc_pos] = (acc_v[:, None] - vals_host[:n_acc, 2:2 + nr]) / 2.0
    # ---- five invariants (settle-style; self-check before assembly) ----
    if not np.array_equal(accepted, fl > min_layer):
        bad = int((accepted != (fl > min_layer)).sum())
        raise Route2AlignmentError(f"production chunk {ci}: accepted inconsistent with first_layer>{min_layer} on {bad} shots")
    if np.any(fail_v[~accepted] != 0) or np.any(rings[~accepted] != 0):
        raise Route2AlignmentError(f"production chunk {ci}: rejected shot has nonzero failure probability")
    tol = 1e-12
    if np.any(rings < -tol) or np.any(rings > 1 + tol) or \
       np.any(fail_v < rings.max(axis=1) - tol) or np.any(fail_v > rings.sum(axis=1) + tol):
        raise Route2AlignmentError(f"production chunk {ci}: per-ring failure probabilities incompatible with the block level")
    if n_acc and not np.all(vals_host[:n_acc, 0] == 1.0):
        raise Route2AlignmentError(f"production chunk {ci}: accepted shot with acc != 1")
    # ---- assembly (dtype aligned with route2_magna.run_chunk; insertion order = the source arr dict order) ----
    arr = {"first_layer": fl, "accepted": accepted, "decoded": accepted.copy(),
           "fail_prob": fail_v, "fail_prob_rings": rings, "weight": np.ones(k_i, np.float64)}
    for key, dtype, fillv in (("g_eff", np.float32, np.nan), ("gap", np.float32, np.nan),
                              ("g_eff_aug", np.float32, np.nan), ("gap_aug", np.float32, np.nan),
                              ("q_balanced", np.float32, np.nan), ("relay_cpu_s", np.float32, np.nan),
                              ("soft_cpu_s", np.float32, np.nan)):
        arr[key] = np.full(k_i, fillv, dtype=dtype)
    arr["converged"] = np.zeros(k_i, bool)
    arr["decode_ok"] = np.zeros(k_i, bool)
    arr["iterations"] = np.full(k_i, -1, np.int32)
    frame = np.zeros((k_i, 2 * nr), np.uint8)
    if n_acc:
        frame[acc_pos] = np.asarray(chunk_dec["predicted"], np.uint8)
        arr["g_eff"][acc_pos] = np.asarray(chunk_dec["g_eff"], np.float64)
        arr["gap"][acc_pos] = np.asarray(chunk_dec["gap"], np.float64)
        arr["g_eff_aug"][acc_pos] = np.asarray(chunk_dec["g_eff_aug"], np.float64)
        arr["gap_aug"][acc_pos] = np.asarray(chunk_dec["gap_aug"], np.float64)
        arr["q_balanced"][acc_pos] = np.asarray(chunk_dec["q_balanced"], np.float64)
        arr["converged"][acc_pos] = np.asarray(chunk_dec["converged"], bool)
        arr["decode_ok"][acc_pos] = np.asarray(chunk_dec["decode_ok"], bool)
        arr["iterations"][acc_pos] = np.asarray(chunk_dec["iterations"], np.int32)
        dets_acc = (np.ascontiguousarray(dets_ready) if dets_ready is not None
                    else np.stack([d_true[i] for i in acc_list]).astype(np.uint8))
        arr["acc_dets_packed"] = np.packbits(dets_acc, axis=1, bitorder="little")
    else:
        arr["acc_dets_packed"] = np.packbits(np.zeros((0, nsyn), np.uint8), axis=1, bitorder="little")
    arr["frame"] = pack_mask(frame)
    if set(arr) != set(CHUNK_FIELDS):
        raise Route2AlignmentError(f"production chunk {ci}: field set mismatch {set(arr) ^ set(CHUNK_FIELDS)}")
    return arr


def chunk_info(arr: dict) -> dict:
    """The info digest settle uses (the return value of the source write_production_chunk)."""
    return {"n": int(arr["accepted"].shape[0]), "accepted": int(arr["accepted"].sum()),
            "converged": int(arr["converged"].sum()), "decode_ok": int(arr["decode_ok"].sum())}


# =====================================================================================
# Serialization and atomic writes
# =====================================================================================
def chunk_digest(arrs, fields=None) -> str:
    """Chunk content digest.

    ``arrs``: a dict or the NpzFile of ``np.load``. In ``fields`` order (default CHUNK_FIELDS), feed each field's
    ``name``, NUL, ``dtype.str``, ``repr(shape)``, NUL, C-contiguous raw bytes, and take the md5 hex. The field
    set must equal ``fields`` exactly; one extra or one missing raises StoreInvariantError. Independent of the file write time, zip layout, and field insertion order.
    """
    if fields is None:
        from run.route2_magna import CHUNK_FIELDS as fields  # noqa: PLC0415,N811
    names = list(arrs.files) if hasattr(arrs, "files") else list(arrs)
    want = list(fields)
    if len(set(names)) != len(names) or set(names) != set(want):
        raise StoreInvariantError(f"chunk_digest: field set mismatch (extra {sorted(set(names) - set(want))},"
                                  f"missing {sorted(set(want) - set(names))})")
    h = hashlib.md5()
    for name in want:
        a = np.ascontiguousarray(np.asarray(arrs[name]))
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(a.dtype.str.encode("ascii"))
        h.update(repr(a.shape).encode("ascii"))
        h.update(b"\0")
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


class ChunkBytes(bytes):
    """Source-format npz bytes with their content digest attached (``write_bytes_atomic`` re-checks after writing)."""
    chunk_digest: str


def serialize_chunk(arr: dict) -> tuple[ChunkBytes, str]:
    """Serialize ``np.savez(**arr)`` (uncompressed) into memory -> (bytes, chunk_digest).

    The returned bytes are a :class:`ChunkBytes` carrying ``.chunk_digest``; writing them via ``write_bytes_atomic``
    reloads and re-verifies automatically (the full-mode check). The digest is computed from content, independent of the zip timestamp inside these bytes.
    """
    digest = chunk_digest(arr)
    buf = io.BytesIO()
    np.savez(buf, **arr)
    data = ChunkBytes(buf.getvalue())
    data.chunk_digest = digest
    return data, digest


def verify_chunk_file(path: Path, digest: str) -> None:
    """Reload the on-disk chunk; its content digest must equal the recorded value, else StoreInvariantError."""
    with np.load(Path(path), allow_pickle=False) as z:
        got = chunk_digest(z)
    if got != digest:
        raise StoreInvariantError(f"{Path(path).name}: post-write check chunk_digest {got} != recorded {digest}")


def write_bytes_atomic(path: Path, data: bytes, *, expect_digest: str | None = None) -> None:
    """tmp + os.replace; the tmp name ends with ``.tmp.npz`` (settle.chunk_files naturally excludes half-written files).

    When ``expect_digest`` (default ``data.chunk_digest``, i.e. the product of ``serialize_chunk``) is non-empty,
    the tmp file is reloaded before the rename and its content digest re-verified; on mismatch the tmp is deleted, an error raised, and no final-name file is left.
    """
    path = Path(path)
    if expect_digest is None:
        expect_digest = getattr(data, "chunk_digest", None)
    tmp = path.with_name(path.name[:-4] + ".tmp.npz" if path.name.endswith(".npz") else path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if expect_digest is not None:
        try:
            verify_chunk_file(tmp, expect_digest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def chunk_path(chunks_dir: Path, ci: int) -> Path:
    return Path(chunks_dir) / D.CHUNK_NAME_FMT.format(i=int(ci))


# =====================================================================================
# Counting histograms and rows selection
# =====================================================================================
def hist_bins(values: np.ndarray) -> np.ndarray:
    """Bin index of each value (int64, 0..HIST_NBINS-1).

    0 = non-finite (settle always treats it as -inf) or < HIST_LO; k in 1..N-2 = [LO+(k-1)*STEP, LO+k*STEP);
    N-1 = >= HIST_HI. First the adjudicated formula ``floor((c - LO)/STEP)`` (float64; STEP is a power of two),
    then one correction against the exact bin edge (LO + t*STEP is exact in float64): for tiny |c| the value
    ``c - LO`` can round onto the bin edge (e.g. c = -1e-30 -> c+48 rounds to 48.0); without the correction
    it would land in [0, 1/64), inconsistent with settle's ``c >= tau`` decision.
    """
    lo, step = float(D.HIST_LO), float(D.HIST_STEP)
    n_in = D.HIST_NBINS - 2
    c = np.asarray(values, dtype=np.float64).ravel()
    out = np.zeros(c.shape, np.int64)
    fin = np.isfinite(c)
    cf = c[fin]
    t = np.floor((cf - lo) / step)
    t = np.clip(t, -1.0, float(n_in))            # -1 = below LO, n_in = >= HI
    t = t.astype(np.int64)
    # exact bin-edge correction (all comparisons exact in float64)
    edge_lo = lo + t.astype(np.float64) * step
    t = np.where((t >= 0) & (cf < edge_lo), t - 1, t)
    edge_hi = lo + (t + 1).astype(np.float64) * step
    t = np.where((t < n_in) & (cf >= edge_hi), t + 1, t)
    out[fin] = np.clip(t + 1, 0, n_in + 1)
    return out


def hist_counts(values: np.ndarray, accepted: np.ndarray) -> np.ndarray:
    """Accepted-only counts over 9218 bins (uint64)."""
    acc = np.asarray(accepted, bool).ravel()
    v = np.asarray(values).ravel()
    if v.shape != acc.shape:
        raise StoreInvariantError(f"histogram input length {v.shape} != accepted {acc.shape}")
    return np.bincount(hist_bins(v[acc]), minlength=D.HIST_NBINS).astype(np.uint64)


def first_layer_row(first_layer: np.ndarray) -> np.ndarray:
    """Counting row of first_layer values 0..FIRST_LAYER_HIST_COLS-1 (int64); out of range raises."""
    fl = np.asarray(first_layer).ravel().astype(np.int64)
    ncol = int(D.FIRST_LAYER_HIST_COLS)
    if fl.size and (int(fl.min()) < 0 or int(fl.max()) >= ncol):
        raise StoreInvariantError(f"first_layer out of range: [{int(fl.min())}, {int(fl.max())}] not in [0, {ncol - 1}]")
    return np.bincount(fl, minlength=ncol).astype(np.int64)


def row_mask(arr: dict) -> np.ndarray:
    """rows_* selection condition: accepted & (fail_prob != 0 | any(fail_prob_rings != 0))."""
    acc = np.asarray(arr["accepted"], bool)
    fp = np.asarray(arr["fail_prob"])
    rings = np.asarray(arr["fail_prob_rings"])
    return acc & ((fp != 0) | (rings != 0).any(axis=1))


def select_rows(arr: dict, ci: int, fields) -> dict:
    """All fields of the selected shots verbatim (dtype unchanged) + rows_chunk, rows_index (in-chunk row numbers).

    acc_dets_packed holds accepted rows only (ascending by accepted shot); all selected shots are accepted, so
    their acceptance rank ``cumsum(accepted) - 1`` picks the row, aligned line-by-line with the other fields.
    """
    m = row_mask(arr)
    idx = np.flatnonzero(m).astype(np.int64)
    acc = np.asarray(arr["accepted"], bool)
    out = {}
    for f in fields:
        a = np.asarray(arr[f])
        if f == "acc_dets_packed":
            if a.shape[0] != int(acc.sum()):
                raise StoreInvariantError(f"chunk {ci}: acc_dets_packed rows {a.shape[0]} != accepted count {int(acc.sum())}")
            rank = np.cumsum(acc, dtype=np.int64) - 1
            out[f] = a[rank[idx]]
        else:
            out[f] = a[idx]
    out["__chunk"] = np.full(idx.size, int(ci), np.int64)
    out["__index"] = idx
    return out


def check_chunk_invariants(arr: dict, min_layer: int, ci: int = -1) -> None:
    """Pre-write self-check (settle.py:447-466 semantics); violations raise StoreInvariantError."""
    acc = np.asarray(arr["accepted"], bool)
    if not np.array_equal(acc, np.asarray(arr["first_layer"]) > int(min_layer)):
        raise StoreInvariantError(f"chunk {ci}: accepted inconsistent with first_layer > {min_layer}")
    if not np.all(np.asarray(arr["weight"]) == 1.0):
        raise StoreInvariantError(f"chunk {ci}: weight not always 1")
    if np.any(np.asarray(arr["fail_prob"])[~acc] != 0):
        raise StoreInvariantError(f"chunk {ci}: rejected shot has nonzero fail_prob")
    if np.any(np.asarray(arr["fail_prob_rings"])[~acc] != 0):
        raise StoreInvariantError(f"chunk {ci}: rejected shot has nonzero fail_prob_rings")


# =====================================================================================
# Per-wave reduced file
# =====================================================================================
class WaveReducer:
    """Accumulate chunk by chunk and write ``wave_reduced.npz`` once at close (tmp + os.replace). Chunk ids must be consecutive from 0."""

    def __init__(self, min_layer: int = D.CIRCUIT_MIN_LAYER, fields=None):
        if fields is None:
            from run.route2_magna import CHUNK_FIELDS  # noqa: PLC0415
            fields = CHUNK_FIELDS
        self.fields = tuple(fields)
        self.min_layer = int(min_layer)
        self.n_shots = 0
        self.n_accepted = 0
        self.n_cap_hit = 0          # this wave's total Relay cap-hit shots over all chunks
        self.chunk_ids: list[int] = []
        self.chunk_digest: list[str] = []
        self.fl_rows: list[np.ndarray] = []
        self.h_g = np.zeros(D.HIST_NBINS, np.uint64)
        self.h_ga = np.zeros(D.HIST_NBINS, np.uint64)
        self.rows: list[dict] = []

    def add(self, ci: int, arr: dict, digest: str, *, n_cap_hit: int) -> None:
        """Accumulate one chunk. ``n_cap_hit`` = the number of shots frozen by the Relay cap in this chunk's decode
        (GpuDecodeBackend.last_n_cap_hit; only accepted shots are decoded, so 0 <= n_cap_hit <= accepted count)."""
        if int(ci) != len(self.chunk_ids):
            raise StoreInvariantError(f"chunk ids must be consecutive: expected {len(self.chunk_ids)}, got {ci}")
        if set(arr) != set(self.fields):
            raise StoreInvariantError(f"chunk {ci}: field set mismatch {set(arr) ^ set(self.fields)}")
        if len(digest) != 32 or any(ch not in "0123456789abcdef" for ch in digest):
            raise StoreInvariantError(f"chunk {ci}: chunk_digest is not 32-char lowercase hex: {digest!r}")
        check_chunk_invariants(arr, self.min_layer, ci)
        if isinstance(n_cap_hit, (bool, np.bool_)) or not isinstance(n_cap_hit, (int, np.integer)):
            raise StoreInvariantError(f"chunk {ci}: n_cap_hit must be an integer, got {type(n_cap_hit).__name__}")
        n_acc_i = int(np.asarray(arr["accepted"], bool).sum())
        if not 0 <= int(n_cap_hit) <= n_acc_i:
            raise StoreInvariantError(f"chunk {ci}: n_cap_hit={int(n_cap_hit)} out of range (accepted {n_acc_i})")
        got = chunk_digest(arr, self.fields)
        if got != digest:
            raise StoreInvariantError(f"chunk {ci}: chunk_digest {digest} != content {got}")
        acc = np.asarray(arr["accepted"], bool)
        flr = first_layer_row(arr["first_layer"])
        hg = hist_counts(arr["g_eff"], acc)
        hga = hist_counts(arr["g_eff_aug"], acc)
        rows = select_rows(arr, ci, self.fields)
        # bookkeeping only after everything succeeded (an error anywhere leaves no half chunk)
        self.chunk_ids.append(int(ci))
        self.chunk_digest.append(digest)
        self.fl_rows.append(flr)
        self.h_g += hg
        self.h_ga += hga
        self.rows.append(rows)
        self.n_shots += int(acc.size)
        self.n_accepted += int(acc.sum())
        self.n_cap_hit += int(n_cap_hit)

    def arrays(self) -> dict:
        if not self.chunk_ids:
            raise StoreInvariantError("no chunks in the wave")
        out = {"n_shots": np.int64(self.n_shots), "n_accepted": np.int64(self.n_accepted),
               "n_cap_hit": np.int64(self.n_cap_hit),
               "chunk_ids": np.asarray(self.chunk_ids, np.int64),
               "chunk_digest": np.asarray(self.chunk_digest, dtype="S32"),
               "first_layer_hist": np.stack(self.fl_rows).astype(np.int64),
               "hist_g_eff": self.h_g.copy(), "hist_g_eff_aug": self.h_ga.copy()}
        for f in self.fields:
            out[f"rows_{f}"] = np.concatenate([r[f] for r in self.rows], axis=0)
        out["rows_chunk"] = np.concatenate([r["__chunk"] for r in self.rows]).astype(np.int64)
        out["rows_index"] = np.concatenate([r["__index"] for r in self.rows]).astype(np.int64)
        return out

    def write(self, path: Path) -> dict:
        """Write the wave file; return the digest (n_shots, n_accepted, n_chunks, n_rows, chunk_digest list)."""
        a = self.arrays()
        if int(a["first_layer_hist"][:, self.min_layer + 1:].sum()) != self.n_accepted:
            raise StoreInvariantError("first_layer_hist inconsistent with n_accepted")
        for k in ("hist_g_eff", "hist_g_eff_aug"):
            if int(a[k].sum()) != self.n_accepted:
                raise StoreInvariantError(f"{k} counts sum != n_accepted")
        buf = io.BytesIO()
        np.savez(buf, **a)
        write_bytes_atomic(Path(path), buf.getvalue())
        return {"n_shots": self.n_shots, "n_accepted": self.n_accepted,
                "n_chunks": len(self.chunk_ids), "n_rows": int(a["rows_chunk"].size),
                "n_cap_hit": int(self.n_cap_hit),
                "chunk_digest": list(self.chunk_digest)}
