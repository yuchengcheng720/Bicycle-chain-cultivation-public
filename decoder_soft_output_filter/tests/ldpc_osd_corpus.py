# -*- coding: utf-8 -*-
"""Shared definitions of the ldpc OSD-CS corpus gate (used by test_ldpc_osd_corpus.py; the generator
script of the development tree shared these definitions so both sides pin one convention).

One "call" = decode(s) on some BpOsdDecoder, recording: converge, the decode output, osd0_decoding,
osdw_decoding, log_prob_ratios.
- Bitwise layer (small-corpus layer): bytes([converge]) + packbits(out) + packbits(osd0) + packbits(osdw).
- Digest (large-corpus layer): the first 8 bytes of sha256(bitwise record + the float64 bytes of
  log_prob_ratios); each group also has a whole-group sha256.
- Flags: converge, osdw != osd0 (meaningful only when OSD is entered), output satisfies the syndrome
  (H out == s; failure <=> syndrome inconsistency).

Decoders are reused per matrix within a group (one decoder per matrix, syndromes fed in call order),
matching production usage.
The fuzz and edge-case inputs are generated deterministically by this module (numpy default_rng,
pinned to numpy 2.5.3); their input digest is also recorded so an RNG drift is not mistaken for a
decoding difference.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import sparse

# Production BP-OSD parameters (= _vendor/forced_gap.BPOSD_KWARGS, CS30); written out here so the
# corpus gate does not depend on mutable state of the module under test
KW_PROD = {"bp_method": "minimum_sum", "ms_scaling_factor": 1.0, "max_iter": 10, "osd_method": "OSD_CS", "osd_order": 30}
CLASS_NAMES = ("same", "forced", "aug")      # sub-problem classes: same, forced_i, augmented (a) (bit i flipped)
PYPI_LDPC_VERSION = "2.4.1"
PYPI_BPOSD_SO_SHA256 = "1a80697917186afd6544f6a0321ea5be221a436b0a591ad3725bb164fb86a785"   # PyPI original _bposd_decoder*.so
N_FULL = 200                                 # per group, the first N_FULL calls store bitwise records


def quant_channel(c: np.ndarray) -> np.ndarray:
    """Flat-value variant quant: priors rounded to one significant digit (many tied LLRs / weights)."""
    return np.array([float(f"{x:.0e}") for x in c], dtype=np.float64)


def unif_channel(c: np.ndarray) -> np.ndarray:
    """Flat-value variant unif: everything 1e-3 (maximal ties)."""
    return np.full_like(np.asarray(c, dtype=np.float64), 1e-3)


def csr_from(indptr, indices, shape) -> sparse.csr_matrix:
    return sparse.csr_matrix((np.ones(len(indices), np.uint8), np.asarray(indices, np.int64), np.asarray(indptr, np.int64)),
                             shape=tuple(int(x) for x in shape))


class Recorder:
    """Accumulates one group's records, digests and flags."""

    def __init__(self):
        self.full = []          # bitwise records of the first N_FULL calls
        self.digests = []       # 8 bytes per call
        self.h = hashlib.sha256()
        self.conv, self.diff, self.sat = [], [], []

    def add(self, dec, H, s):
        out = np.asarray(dec.decode(s)).astype(np.uint8)
        conv = bool(dec.converge)
        osd0 = np.asarray(dec.osd0_decoding).astype(np.uint8)
        osdw = np.asarray(dec.osdw_decoding).astype(np.uint8)
        llr = np.asarray(dec.log_prob_ratios, dtype=np.float64)
        rec = bytes([conv]) + np.packbits(out).tobytes() + np.packbits(osd0).tobytes() + np.packbits(osdw).tobytes()
        d = hashlib.sha256(rec + llr.tobytes()).digest()
        self.h.update(d)
        self.digests.append(d[:8])
        if len(self.full) < N_FULL:
            self.full.append(rec)
        self.conv.append(conv)
        self.diff.append((not conv) and not np.array_equal(osd0, osdw))
        self.sat.append(bool(np.array_equal((H @ out.astype(np.int64)) % 2, np.asarray(s, dtype=np.int64))))

    def arrays(self, prefix: str) -> dict:
        lens = np.array([len(r) for r in self.full], np.int32)
        return {
            f"{prefix}__digest": np.frombuffer(b"".join(self.digests), np.uint8).reshape(-1, 8).copy(),
            f"{prefix}__sha256": np.frombuffer(self.h.digest(), np.uint8).copy(),
            f"{prefix}__full": np.frombuffer(b"".join(self.full), np.uint8).copy(),
            f"{prefix}__full_len": lens,
            f"{prefix}__conv": np.packbits(np.array(self.conv, bool)),
            f"{prefix}__diff": np.packbits(np.array(self.diff, bool)),
            f"{prefix}__sat": np.packbits(np.array(self.sat, bool)),
            f"{prefix}__n": np.array(len(self.digests)),
        }

    def stats(self) -> dict:
        c = np.array(self.conv, bool)
        n = len(c)
        osd = int((~c).sum())
        return {"n": n, "osd": osd, "frac_osd": osd / max(n, 1),
                "frac_diff_of_osd": int(np.sum(self.diff)) / max(osd, 1),
                "frac_unsat": int(n - np.sum(self.sat)) / max(n, 1)}


# ---------------------------------------------------------------- circuit-line corpus (v1 / v2)
def line_matrices(z, line: str):
    nm = int(z[f"{line}__n_mats"])
    mats = [csr_from(z[f"{line}__m{i}_indptr"], z[f"{line}__m{i}_indices"], z[f"{line}__m{i}_shape"]) for i in range(nm)]
    chans = [np.asarray(z[f"{line}__chan{int(z[f'{line}__chan_of'][i])}"], np.float64) for i in range(nm)]
    return mats, chans


def line_groups(z, line: str):
    """Returns [(group name, [(matrix index, syndrome), ...], prior transform)]; syndromes all come
    from the inputs fixture."""
    groups = []
    for var in ("real", "quant", "unif", "rand", "samp"):
        mid = z[f"{line}__{var}_mid"]
        P = z[f"{line}__{var}_syn"]
        m_len = z[f"{line}__{var}_len"]
        calls = [(int(mid[j]), np.unpackbits(P[j], count=int(m_len[j]))) for j in range(len(mid))]
        tf = {"quant": quant_channel, "unif": unif_channel}.get(var)
        groups.append((f"{line}_{var}", calls, tf))
    return groups


def run_line_group(mats, chans, calls, tf, BpOsdDecoder) -> Recorder:
    rec = Recorder()
    decs = {}
    for m, s in calls:
        if m not in decs:
            ch = chans[m] if tf is None else tf(chans[m])
            decs[m] = BpOsdDecoder(mats[m], error_channel=ch.tolist(), **KW_PROD)
        rec.add(decs[m], mats[m], s)
    return rec


def line_input_digest(z, line: str) -> str:
    h = hashlib.sha256()
    for k in sorted(k for k in z.files if k.startswith(line + "__")):
        a = np.ascontiguousarray(z[k])
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- random small-matrix fuzz
def _gf2_rank(H: np.ndarray) -> int:
    A = H.astype(bool).copy()
    r = 0
    for c in range(A.shape[1]):
        if r == A.shape[0]:
            break
        nz = np.flatnonzero(A[r:, c])
        if len(nz) == 0:
            continue
        p = r + nz[0]
        A[[r, p]] = A[[p, r]]
        rows = np.flatnonzero(A[:, c])
        rows = rows[rows != r]
        A[rows] ^= A[r]
        r += 1
    return r


def fuzz_jobs(seed: int, n_cases: int):
    """Generate fuzz jobs: each = (H uint8 dense, priors, kwargs, [12 syndromes], label).
    Coverage: rank deficiency (row sums), zero / duplicate columns, four prior families (continuous /
    few tied values / all equal / powers of ten), consistent and random (mostly inconsistent)
    syndromes, OSD_CS orders 1..min(30,k) (including order == k) and small OSD_E orders, max_iter
    1..10, min-sum scaling {1.0, 0.625, 0.0}."""
    rng = np.random.default_rng(seed)
    jobs = []
    for case in range(n_cases):
        m = int(rng.integers(4, 60))
        n = int(rng.integers(m + 2, 6 * m + 10))
        dens = rng.uniform(0.03, 0.3)
        H = (rng.random((m, n)) < dens).astype(np.uint8)
        if rng.random() < 0.5:
            for _ in range(int(rng.integers(1, 4))):
                a, b, c = rng.integers(0, m, 3)
                H[c] = H[a] ^ H[b]
        if rng.random() < 0.3:
            H[:, rng.integers(0, n)] = 0
            j = rng.integers(0, n)
            H[:, rng.integers(0, n)] = H[:, j]
        mode = int(rng.integers(0, 4))
        if mode == 0:
            ch = rng.uniform(1e-4, 0.2, n)
        elif mode == 1:
            ch = np.round(rng.uniform(1e-3, 0.1, n), 2) + 1e-3
        elif mode == 2:
            ch = np.full(n, 0.01)
        else:
            ch = 10.0 ** rng.integers(-4, -1, n).astype(float)
        method = "OSD_CS" if rng.random() < 0.85 else "OSD_E"
        order = int(rng.integers(1, 31)) if method == "OSD_CS" else int(rng.integers(1, 6))
        kw = {"bp_method": "minimum_sum", "ms_scaling_factor": float(rng.choice([1.0, 0.625, 0.0])),
              "max_iter": int(rng.integers(1, 11)), "osd_method": method, "osd_order": order}
        k = n - _gf2_rank(H)
        kw["osd_order"] = max(1, min(kw["osd_order"], k))     # osd_order > k is an upstream out-of-bounds write (UB), not tested
        syns = []
        for t in range(12):
            if t % 3 == 2:
                s = (rng.random(m) < 0.3).astype(np.uint8)
            else:
                e = (rng.random(n) < ch * (1 + 3 * (t % 3))).astype(np.uint8)
                s = (H.astype(np.int64) @ e % 2).astype(np.uint8)
            syns.append(s)
        jobs.append((H, ch, kw, syns, f"fuzz{case}"))
    return jobs


# ---------------------------------------------------------------- edge cases
def _full_row_rank(rng, m, n, dens=0.3):
    while True:
        H = (rng.random((m, n)) < dens).astype(np.uint8)
        if _gf2_rank(H) == m:
            return H


def edge_jobs():
    """Edge cases: (H, priors, kwargs, syndrome list, label, setter actions). Setter actions are
    applied after construction and before decoding (the Python-level setters do not re-run
    osd_setup)."""
    rng = np.random.default_rng(20261014)
    jobs = []

    def syn_list(H, ch, n_cons=6, n_rand=4, boost=3.0):
        out = []
        for t in range(n_cons):
            e = (rng.random(H.shape[1]) < np.clip(np.nan_to_num(ch, nan=0.05) * boost, 0, 0.5)).astype(np.uint8)
            out.append((H.astype(np.int64) @ e % 2).astype(np.uint8))
        for t in range(n_rand):
            out.append((rng.random(H.shape[0]) < 0.4).astype(np.uint8))
        return out

    def add(tag, H, ch, kw, syns=None, setters=()):
        H = np.asarray(H, np.uint8)
        ch = np.asarray(ch, np.float64)
        jobs.append((H, ch, dict(kw), syns if syns is not None else syn_list(H, ch), tag, tuple(setters)))

    base = dict(bp_method="minimum_sum", ms_scaling_factor=1.0, max_iter=3, osd_method="OSD_CS")
    # zero syndrome (Python level returns zero directly, no BP/OSD) alternating with normal syndromes
    H = _full_row_rank(rng, 12, 40)
    ch = rng.uniform(1e-3, 0.05, 40)
    z0 = np.zeros(12, np.uint8)
    add("zero_syndrome", H, ch, dict(base, osd_order=8), [z0] + syn_list(H, ch) + [z0])
    # osd_order == k (k small; includes k = 1)
    for (m, n) in ((20, 25), (30, 31), (10, 18)):
        H = _full_row_rank(rng, m, n)
        add(f"order_eq_k_{m}x{n}", H, rng.uniform(1e-3, 0.1, n), dict(base, osd_order=n - m))
    # full rank reached before the column tail (rref's rank == m break path): wide matrix, full rank
    # within the first few columns
    H = np.concatenate([np.eye(15, dtype=np.uint8), (rng.random((15, 60)) < 0.2).astype(np.uint8)], axis=1)
    add("full_rank_break_eye_first", H, np.concatenate([np.full(15, 1e-4), rng.uniform(0.01, 0.2, 60)]), dict(base, osd_order=20))
    H = _full_row_rank(rng, 25, 200, 0.1)
    add("full_rank_break_wide", H, rng.uniform(1e-3, 0.1, 200), dict(base, osd_order=30))
    # tall matrix m > n (max_rank = n)
    Ht = (rng.random((40, 25)) < 0.25).astype(np.uint8)
    Ht[:, 20:25] = Ht[:, 0:5]                                    # column rank deficiency -> k >= 5
    add("tall_m_gt_n", Ht, rng.uniform(1e-3, 0.1, 25), dict(base, osd_order=max(1, min(5, 25 - _gf2_rank(Ht)))))
    # columns with p = 1 (weight log(1/1) = 0, LLR = -inf)
    H = _full_row_rank(rng, 15, 60)
    ch = rng.uniform(1e-3, 0.1, 60); ch[[3, 17, 40]] = 1.0
    add("p_eq_1_columns", H, ch, dict(base, osd_order=12))
    # very small p (1e-300, smallest subnormal 5e-324 -> LLR = +inf, 1e-30)
    H = _full_row_rank(rng, 15, 60)
    ch = rng.uniform(1e-3, 0.1, 60); ch[[1, 2]] = 1e-300; ch[[5]] = 5e-324; ch[[9, 10]] = 1e-30
    add("tiny_p", H, ch, dict(base, osd_order=12))
    # p = 0 (weight +inf), p > 1 (negative weight -> disables early truncation), p = NaN (LLR NaN ->
    # non-strict-weak-ordering in the sort comparison)
    H = _full_row_rank(rng, 15, 60)
    ch = rng.uniform(1e-3, 0.1, 60); ch[[0, 30]] = 0.0
    add("p_eq_0", H, ch, dict(base, osd_order=12))
    ch = rng.uniform(1e-3, 0.1, 60); ch[[4, 44]] = 1.5
    add("p_gt_1_negative_weight", H, ch, dict(base, osd_order=12))
    ch = rng.uniform(1e-3, 0.1, 60); ch[[7, 8, 50]] = np.nan
    add("p_nan", H, ch, dict(base, osd_order=12))
    # row rank deficiency (two rows are sums of others) + random syndromes: mostly inconsistent ->
    # the C path (rref + incremental candidates); plus one batch with mixed anomalous priors
    Hd = _full_row_rank(rng, 18, 70)
    Hd[16] = Hd[0] ^ Hd[5]
    Hd[17] = Hd[3] ^ Hd[9] ^ Hd[11]
    chd = rng.uniform(1e-3, 0.1, 70)
    add("rank_deficient_inconsistent", Hd, chd, dict(base, osd_order=15), syn_list(Hd, chd, n_cons=4, n_rand=8))
    ch2 = chd.copy(); ch2[[1, 2]] = 0.0; ch2[[6]] = 1.0; ch2[[12, 13]] = 1.5; ch2[[20]] = np.nan; ch2[[30, 31]] = 1e-300
    add("rank_deficient_inconsistent_p_edge", Hd, ch2, dict(base, osd_order=15), syn_list(Hd, ch2, n_cons=4, n_rand=8))
    # all 0.5 (all LLRs zero, the sort is all-tied)
    add("all_half", H, np.full(60, 0.5), dict(base, osd_order=10))
    # single-column matrices: nonzero column (k = 0, order 1 -> the upstream original path) and zero
    # column (k = 1, order 1 -> the fast path)
    add("single_column_nonzero", np.ones((3, 1), np.uint8), [0.01], dict(base, osd_order=1),
        [np.array([1, 1, 1], np.uint8), np.array([1, 0, 1], np.uint8), np.array([0, 1, 0], np.uint8)])
    add("single_column_zero", np.zeros((3, 1), np.uint8), [0.01], dict(base, osd_order=1),
        [np.array([1, 0, 0], np.uint8), np.array([0, 1, 1], np.uint8)])
    # empty columns (several zero ones) + duplicate column
    H = _full_row_rank(rng, 15, 60)
    H[:, [2, 20, 33]] = 0
    H[:, 41] = H[:, 11]
    add("empty_and_duplicate_columns", H, rng.uniform(1e-3, 0.1, 60), dict(base, osd_order=14))
    # order 1 (no pair candidates)
    H = _full_row_rank(rng, 20, 70)
    add("order_1", H, rng.uniform(1e-3, 0.1, 70), dict(base, osd_order=1))
    # changing osd_order / osd_method after construction (the upstream setter does not re-run
    # osd_setup: the candidate chain stays as at construction; order 0 -> the fast_solve path)
    H = _full_row_rank(rng, 20, 90)
    ch = rng.uniform(1e-3, 0.1, 90)
    add("setter_order_down", H, ch, dict(base, osd_order=10), setters=(("osd_order", 3),))
    add("setter_order_up", H, ch, dict(base, osd_order=3), setters=(("osd_order", 25),))
    add("setter_order_zero", H, ch, dict(base, osd_order=10), setters=(("osd_order", 0),))
    add("setter_method_to_osd_e", H, ch, dict(base, osd_order=6), setters=(("osd_method", "OSD_E"),))
    add("setter_method_cs_from_osd_e", H, ch, dict(base, osd_method="OSD_E", osd_order=4), setters=(("osd_method", "OSD_CS"),))
    # OSD_E and OSD_0 (behaviour must be completely unchanged)
    add("osd_e_order_6", H, ch, dict(base, osd_method="OSD_E", osd_order=6))
    add("osd_0", H, ch, dict(base, osd_method="OSD_0", osd_order=0))
    # distributed scaling (ms_scaling_factor = 0, the distillation usage) + long runs
    add("ms_scaling_0_iter100", H, ch, dict(base, ms_scaling_factor=0.0, max_iter=100, osd_order=10))
    return jobs


def run_jobs(jobs, BpOsdDecoder) -> tuple[Recorder, list]:
    rec = Recorder()
    tags = []
    for job in jobs:
        H, ch, kw, syns, tag = job[:5]
        setters = job[5] if len(job) > 5 else ()
        Hs = sparse.csr_matrix(H)
        dec = BpOsdDecoder(Hs, error_channel=np.asarray(ch, np.float64).tolist(), **kw)
        for name, val in setters:
            setattr(dec, name, val)
        for s in syns:
            rec.add(dec, Hs, np.asarray(s, np.uint8))
            tags.append(tag)
    return rec, tags


def jobs_input_digest(jobs) -> str:
    h = hashlib.sha256()
    for job in jobs:
        H, ch, kw, syns, tag = job[:5]
        setters = job[5] if len(job) > 5 else ()
        h.update(np.ascontiguousarray(H, np.uint8).tobytes() + str(H.shape).encode())
        h.update(np.ascontiguousarray(ch, np.float64).tobytes())
        h.update(json.dumps(kw, sort_keys=True).encode() + json.dumps(list(setters)).encode() + tag.encode())
        for s in syns:
            h.update(np.ascontiguousarray(s, np.uint8).tobytes())
    return h.hexdigest()
