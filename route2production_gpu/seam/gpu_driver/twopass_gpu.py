# -*- coding: utf-8 -*-
"""Pass-3 acceptance sweep (same-stream Philox replay) + trajectory-consistency gate + settlement on device.

Convention (the same Philox stream as the pass-1 prescreen, philox_sampler.py):
- **Trajectory = a pure function of (seed, gid)**: every native consumption of the Python rng goes
  through ``rng.getrandbits(64)`` (execution hooks); ``PhiloxRng`` makes each call return
  Philox(STREAM_RNG, i, gid). call#0 = the sector sampling seed
  (the low bits of sample_boundary's std::mt19937_64(seed), verified against OEIS A221558;
  oracle 4/4 agreement); call#1.. = the marginal-word sampling seeds. Noise actions = the
  same pass-1 Philox noise stream (replayed per gid).
- **pass-1 v2 kernel**: one shot per thread -- the noise draw (same as pass1) + the sector
  (an mt19937_64 replication of 71 bits) + the full 1103-bit detector syndrome
  (syndrome = syn0 ⊕ per-action rows ⊕ M·sector; all GF(2), oracle differential extraction)
  + the layer≤3 accept flag, in a single kernel.
- **pass-3 (native segment, feeding the draw)**: formal-task handle + a lookup controller
  injecting the stored decode results + ``PhiloxRng`` + the pass-1 noise-draw replay → the S1
  snapshot (capture format); trajectory-consistency gate: the same shot's pass1 (kernel
  syndrome/accept flag) and pass3 (det_rec·samples recomputed syndrome) must match bitwise (hard requirement).
- **S1 → the query engine**: NVRTC (preferred) runs the 13 queries over each snapshot batch.
- **Settlement on device**: the settlement kernel reads the engine's OUTS directly (13×5 int64
  per shot, [q][coeff][shot] layout) -- value = c0·2^p (the theoretical real; c1..c3≠0 sets a
  flag), per-shot contribution = value/history; the Chan merge (count/mean/M2) of
  acc/fid/mom0..9 + κ + per-ring failures (acc−m_r)/2 happens on device; only the aggregate doubles cross back per batch.

Numerics convention (as in magna PR #5, https://github.com/itpyi/magna/pull/5:
no draw may fail on coefficient size): the settlement's Z[ω]→double takes only
c0·2^p (the exact real-theory path); a nonzero imaginary part of the coefficients sets a
flag and never aborts the batch; the count ≤ 2^53 and batch ≤ 1e6 clauses carry over; there is no "drop on overflow" path.
"""
from __future__ import annotations

import ctypes
import time

import numpy as np

from route2production_gpu.config import defaults as D
from route2production_gpu.config.driver import relay_asset

from .cuda_graph import device_sync  # noqa: E402  device sync mutually exclusive with capture windows

WORD_CACHE = relay_asset(D.ASSET_WORD_ROWS)
SEC_DIM = 71
NSYN = 1103
SYN_W = (NSYN + 63) // 64  # 18
MAX_FIRES = 128
BATCH_INSTANCES = (256, 1024, 4096, 16384)
BLOCK = 128
STREAM_RNG = 0x52524E47

from .philox_sampler import (  # noqa: F401  (shared Philox/mt machinery)
    _philox_block,
    _philox_call_index,
    mt19937_64_low_bits,
    PhiloxRng,
    load_categories,
)


# ---------------------------------------------------------------- tables
def load_pass3_tables() -> dict:
    """Full-syndrome rows per action + sector map (M, syn0) + acc mask.

    Derived offline from the oracle-extracted word rows
    (out/philox_word_rows.npz): syn_row[a] = det_rec @ word_row[a];
    M/syn0 = affine fit of syndrome(sector) at the empty draw."""
    ps = np.load(relay_asset(D.ASSET_PRESCREEN))
    W = (ps["det_rec"] & 1).astype(np.uint8)  # (1103, 1215)
    acc_idx = ps["acc_idx"]
    z = np.load(WORD_CACHE)
    rows_words = z["rows"]  # (n_actions, 20) u64
    nw = int(z["nw"])
    n_rec = int(z["n_rec"])

    def unpack_rows(packed):
        bits = np.unpackbits(packed.view(np.uint8).reshape(len(packed), -1),
                             axis=1, bitorder="little")[:, :n_rec]
        return bits.astype(np.uint8)

    wb = unpack_rows(rows_words)  # (n_actions, 1215) — 20MB as u8
    syn_rows = np.zeros((len(wb), SYN_W), np.uint64)
    Wf = W.astype(np.float32)  # 0/1 sums <= 1215: exact in f32; BLAS path
    pad = SYN_W * 64 - NSYN
    for a in range(0, len(wb), 4096):
        block = wb[a : a + 4096]
        syn = (block.astype(np.float32) @ Wf.T).astype(np.int64) & 1  # sums <= 1215 exact in f32
        padded = np.concatenate([syn, np.zeros((len(block), pad), np.uint8)], axis=1)
        syn_rows[a : a + 4096] = np.packbits(padded, axis=1, bitorder="little").view("<u8")
    # syn0 + M from the fit data (sector affine, verified residual-zero)
    fit_sec = z["sector_fit"]  # (140, 71)
    fit_syn = unpack_rows(z["fit_syn"])[:, :NSYN]  # (140, 1103) detector syndrome
    # solve syndrome = c ^ M·sector over GF(2): unknowns per column c_j, M[:, j]
    A = np.concatenate([fit_sec, np.ones((len(fit_sec), 1), np.uint8)], axis=1)  # (140, 72)
    # elimination
    sysm = np.concatenate([A, fit_syn], axis=1).astype(np.uint8)
    nrows = sysm.shape[0]
    r = 0
    piv = []
    for c in range(72):
        p = next((i for i in range(r, nrows) if sysm[i, c]), None)
        if p is None:
            continue
        sysm[[r, p]] = sysm[[p, r]]
        for i in range(nrows):
            if i != r and sysm[i, c]:
                sysm[i] ^= sysm[r]
        piv.append((r, c))
        r += 1
    if int(sysm[r:, 72:].any()):
        raise ValueError("sector affine fit has residual (model broken)")
    # least-norm solution: pivot rows give x with x[c]=1 contributions
    X = np.zeros((72, NSYN), np.uint8)
    for (rr, cc) in piv:
        X[cc] = sysm[rr, 72:]
    # explicit consistency check: A @ X == fit_syn over ALL 140 fit rows
    recon = ((A.astype(np.uint64) @ X.astype(np.uint64)) & 1).astype(np.uint8)
    if not np.array_equal(recon, fit_syn):
        raise ValueError("sector affine solution does not reproduce the fit data")
    syn0_bits = X[71]
    M = X[:SEC_DIM]  # (71, 1103)
    pad = SYN_W * 64 - NSYN
    def packrow(bits):
        padded = np.concatenate([bits, np.zeros(pad, np.uint8)])
        return np.packbits(padded, bitorder="little").view("<u8").copy()
    accmask = np.zeros(NSYN, np.uint8)
    accmask[acc_idx] = 1
    return {
        "cat": load_categories(),
        "syn_rows": syn_rows,
        "syn0": packrow(syn0_bits),
        "m_rows": np.array([packrow(M[j]) for j in range(SEC_DIM)]),
        "accmask": packrow(accmask),
        "n_actions": len(wb),
    }


# ---------------------------------------------------------------- host control
def pass1v2_host(seed: int, gids, T: dict, chunk: int = 512) -> dict:
    """CPU control path for the v2 kernel (same algorithm, bitwise).

    Vectorised over shots per category (the noise stream matches the kernel
    category loop); the sector replication is a vectorised std::mt19937_64 of
    Philox STREAM_RNG call #0 (uint64 wraparound intended)."""
    from .philox_sampler import philox_pair

    gids = np.asarray(gids, np.uint64)
    n = len(gids)
    th = T["cat"]["thresholds"]
    off = T["cat"]["offsets"].astype(np.uint32)
    cnt = T["cat"]["counts"].astype(np.uint64)
    syn_rows = T["syn_rows"]
    m_rows = T["m_rows"]
    accmask = T["accmask"]
    syn0 = T["syn0"]
    out = {
        "actions": np.zeros((n, MAX_FIRES), np.uint32),
        "n_fires": np.zeros(n, np.uint32),
        "syndrome": np.zeros((n, SYN_W), np.uint64),
        "sector": np.zeros((n, 2), np.uint64),
        "accept": np.zeros(n, np.uint8),
    }
    MULT = np.uint64(0x5851F42D4C957F2D)
    MATRIX_A = np.uint64(0xB5026F5AA96619E9)
    UM = np.uint64(0xFFFFFFFF80000000)
    LM = np.uint64(0x7FFFFFFF)
    for lo in range(0, n, chunk):
        g = gids[lo : lo + chunk]
        m = len(g)
        syn = np.tile(syn0, (m, 1))
        nf = np.zeros(m, np.uint32)
        overflow = np.zeros(m, bool)
        for c in range(len(th)):
            u_fire, u_cat = philox_pair(np.uint32(c), g, seed)
            fired = u_fire < th[c]
            if not fired.any():
                continue
            idx = np.nonzero(fired)[0]
            k = cnt[c]
            acts = off[c] + (u_cat[idx] % k)  # k == 1 -> zeros (uniform mod 1)
            syn[idx] ^= syn_rows[acts]
            room = nf[idx] < MAX_FIRES
            ridx = idx[room]
            out["actions"][lo + ridx, nf[ridx]] = acts[room]
            overflow[idx[~room]] = True
            nf[idx] += 1
        # sector: mt19937_64(Philox STREAM_RNG call #0) low 71 bits
        v0, _ = philox_pair(np.uint32(STREAM_RNG), g, seed)
        with np.errstate(over="ignore"):
            mt = np.zeros((m, SEC_DIM + 157), np.uint64)
            mt[:, 0] = v0
            for i in range(1, SEC_DIM + 157):
                mt[:, i] = MULT * (mt[:, i - 1] ^ (mt[:, i - 1] >> np.uint64(62))) + np.uint64(i)
            bits = np.zeros((m, SEC_DIM), np.uint8)
            for j in range(SEC_DIM):
                y = (mt[:, j] & UM) | (mt[:, j + 1] & LM)
                v = mt[:, j + 156] ^ (y >> np.uint64(1))
                odd = (y & np.uint64(1)).astype(bool)
                v = np.where(odd, v ^ MATRIX_A, v)
                v = v ^ ((v >> np.uint64(29)) & np.uint64(0x5555555555555555))
                v = (v ^ ((v << np.uint64(17)) & np.uint64(0x71D67FFFEDA60000)))
                v = (v ^ ((v << np.uint64(37)) & np.uint64(0xFFF7EEE000000000)))
                v = v ^ (v >> np.uint64(43))
                bits[:, j] = (v & np.uint64(1)).astype(np.uint8)
                sel = bits[:, j] == 1
                syn[sel] ^= m_rows[j]
        secw = np.zeros((m, 2), np.uint64)
        for j in range(SEC_DIM):
            sel = bits[:, j] == 1
            secw[sel, j >> 6] |= np.uint64(1 << (j & 63))
        out["n_fires"][lo : lo + m] = np.where(overflow, np.uint32(0xFFFFFFFF), nf)
        out["syndrome"][lo : lo + m] = syn
        out["sector"][lo : lo + m] = secw
        out["accept"][lo : lo + m] = (
            ~(syn & accmask).any(axis=1)).astype(np.uint8)
    return out


# ---------------------------------------------------------------- kernels
_CUDA_V2 = r"""
#define u32 unsigned int
#define u64 unsigned long long
#define i64 long long
#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u

__device__ __forceinline__ void philox10(u32& c0, u32& c1, u32& c2, u32& c3,
                                         u32 k0, u32 k1) {
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        if (r) { k0 += PHILOX_W0; k1 += PHILOX_W1; }
        u64 m0 = (u64)c0 * PHILOX_M0;
        u64 m2 = (u64)c2 * PHILOX_M1;
        u32 hi0 = (u32)(m0 >> 32), lo0 = (u32)m0;
        u32 hi2 = (u32)(m2 >> 32), lo2 = (u32)m2;
        u32 n0 = hi2 ^ c1 ^ k0, n1 = lo2, n2 = hi0 ^ c3 ^ k1, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
}

// std::mt19937_64 low bits (twist first; <= 71 outputs need state 0..226)
__device__ __forceinline__ void mt64_low_bits(u64 seed, int count, u64* secw,
                                              u64* scratch /* >= 228 words */) {
    const u64 M64 = 0xFFFFFFFFFFFFFFFFull;
    const u64 MULT = 0x5851F42D4C957F2Dull;
    const u64 MATRIX_A = 0xB5026F5AA96619E9ull;
    const u64 UM = 0xFFFFFFFF80000000ull;
    const u64 LM = 0x7FFFFFFFull;
    const int NN = 312, MM = 156;
    int hi = count + MM + 1;
    if (hi > NN) hi = NN;
    scratch[0] = seed;
    for (int i = 1; i < hi; ++i)
        scratch[i] = (MULT * ((scratch[i-1] ^ (scratch[i-1] >> 62)) & M64)
                      + (u64)i) & M64;
    for (int j = 0; j < count; ++j) {
        u64 y = (scratch[j] & UM) | (scratch[j+1] & LM);
        u64 v = scratch[j+MM] ^ (y >> 1);
        if (y & 1ull) v ^= MATRIX_A;
        v ^= (v >> 29) & 0x5555555555555555ull;
        v = (v ^ ((v << 17) & 0x71D67FFFEDA60000ull)) & M64;
        v = (v ^ ((v << 37) & 0xFFF7EEE000000000ull)) & M64;
        v ^= v >> 43;
        if (v & 1ull) secw[j >> 6] |= (1ull << (j & 63));
    }
}

// ---- pass-1 v2: noise + sector + full syndrome + accept, one thread/shot ----
extern "C" __global__ void __launch_bounds__(@BLOCK@)
bc_pass1v2_@BATCH@(const u64* TH, const u32* OFF, const u32* CNT,
                  const u64* SYN_ROWS, const u64* S0, const u64* MROWS,
                  const u64* ACCMASK,
                  u32* OUT_ACT, u32* OUT_NF, u64* OUT_SYN, u64* OUT_SEC,
                  unsigned char* OUT_ACC, u64 seed, u64 gid_base, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    u64 gid = gid_base + (u64)(unsigned)tid;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    u64 syn[@SYNW@];
    #pragma unroll
    for (int q = 0; q < @SYNW@; ++q) syn[q] = S0[q];
    u32 nf = 0;
    bool overflow = false;
    for (int c = 0; c < @NCAT@; ++c) {
        u32 c0 = (u32)c, c1 = 0, c2 = (u32)gid, c3 = (u32)(gid >> 32);
        philox10(c0, c1, c2, c3, k0, k1);
        u64 u_fire = (u64)c0 | ((u64)c1 << 32);
        u64 u_cat = (u64)c2 | ((u64)c3 << 32);
        if (u_fire < TH[c]) {
            u32 k = CNT[c];
            u32 a = OFF[c] + (k > 1 ? (u32)(u_cat % (u64)k) : 0u);
            const u64* s = SYN_ROWS + (size_t)a * @SYNW@;
            #pragma unroll
            for (int q = 0; q < @SYNW@; ++q) syn[q] ^= s[q];
            if (nf < @MAXF@) OUT_ACT[(size_t)tid * @MAXF@ + nf] = a;
            else overflow = true;
            ++nf;
        }
    }
    // sector: Philox STREAM_RNG call 0 -> mt19937_64 low bits
    u32 s0 = @STREAMRNG@, s1 = 0, s2 = (u32)gid, s3 = (u32)(gid >> 32);
    philox10(s0, s1, s2, s3, k0, k1);
    u64 v0 = (u64)s0 | ((u64)s1 << 32);
    u64 secw[2]; secw[0] = 0ull; secw[1] = 0ull;
    u64 scratch[228];
    mt64_low_bits(v0, @SECDIM@, secw, scratch);
    #pragma unroll
    for (int q = 0; q < 2; ++q) OUT_SEC[(size_t)tid * 2 + q] = secw[q];
    for (int j = 0; j < @SECDIM@; ++j) {
        if ((secw[j >> 6] >> (j & 63)) & 1ull) {
            const u64* m = MROWS + (size_t)j * @SYNW@;
            #pragma unroll
            for (int q = 0; q < @SYNW@; ++q) syn[q] ^= m[q];
        }
    }
    OUT_NF[tid] = overflow ? 0xFFFFFFFFu : nf;
    u64* so = OUT_SYN + (size_t)tid * @SYNW@;
    u64 accword = 0ull;
    #pragma unroll
    for (int q = 0; q < @SYNW@; ++q) { so[q] = syn[q]; accword |= syn[q] & ACCMASK[q]; }
    OUT_ACC[tid] = (unsigned char)(accword == 0ull ? 1 : 0);
}
"""

_CUDA_SETTLE = r"""
#define i64 long long
#define u32 unsigned int

// ---- settlement: per-shot contributions + strictly sequential Chan merge ------
// OUTS layout: [q][coeff][shot], q = 0 acc, 1 fid, 2..11 moments, 12 history.
// value = ldexp(c0, p) (exact real path; c1..c3 != 0 sets FLAG, never aborts —
// the graded convention of magna PR #5). contribution = value / history.
// Quantities (NQ=23): acc, fid, mom0..9, kappa(=acc!=0), ring-fail_r=(acc-mom_r)/2.
// history==0 rows are skipped (counted host-side as n - count).
// Phase A (one thread/shot) writes a STRIDE=25 row: 23 contributions +
// [23]=good marker + [24]=imaginary marker. Phase B (single thread) replays a
// strictly sequential Chan merge — deterministic order, __d*_rn intrinsics so
// the host mirror (same IEEE ops, same order) is bitwise-equal.
#define NQ 23
#define STRIDE 25

extern "C" __global__ void __launch_bounds__(@BLOCK@)
bc_settleA_@BATCH@(const i64* OUTS, double* VALS, int n, int fid_shift)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    double* v = VALS + (size_t)tid * STRIDE;
    #pragma unroll
    for (int q = 0; q < STRIDE; ++q) v[q] = 0.0;
    bool imag = false;
    for (int q = 0; q < 13; ++q)
        if (OUTS[(size_t)q * 5 * n + n + tid] || OUTS[(size_t)q * 5 * n + 2 * n + tid]
            || OUTS[(size_t)q * 5 * n + 3 * n + tid]) imag = true;
    double h = ldexp((double)OUTS[(size_t)12 * 5 * n + tid],
                     (int)OUTS[(size_t)12 * 5 * n + 4 * n + tid]);
    if (h == 0.0) { v[24] = imag ? 1.0 : 0.0; return; }  // skipped row
    double acc = __ddiv_rn(ldexp((double)OUTS[tid], (int)OUTS[4 * n + tid]), h);
    v[0] = acc;
    // slot 1 carries the raw fidelity query; the settlement quantity is
    // target_success = fidelity * 2^traced_count (power shift only, c intact)
    v[1] = __ddiv_rn(ldexp((double)OUTS[(size_t)5 * n + tid],
                           (int)OUTS[(size_t)5 * n + 4 * n + tid] + fid_shift), h);
    for (int r = 0; r < 10; ++r)
        v[2 + r] = __ddiv_rn(ldexp((double)OUTS[(size_t)(2 + r) * 5 * n + tid],
                                   (int)OUTS[(size_t)(2 + r) * 5 * n + 4 * n + tid]), h);
    v[12] = acc != 0.0 ? 1.0 : 0.0;
    for (int r = 0; r < 10; ++r)
        v[13 + r] = __ddiv_rn(__dsub_rn(acc, v[2 + r]), 2.0);
    v[23] = 1.0;            // good marker
    v[24] = imag ? 1.0 : 0.0;
}

__device__ __forceinline__ void settleB_core(const double* VALS, double* OUT_AGG,
                                             unsigned char* OUT_FLAG, int n)
{
    if (threadIdx.x || blockIdx.x) return;
    double cnt[NQ], mean[NQ], m2[NQ];
    for (int q = 0; q < NQ; ++q) { cnt[q] = 0.0; mean[q] = 0.0; m2[q] = 0.0; }
    unsigned char fl = 0;
    for (int i = 0; i < n; ++i) {
        const double* v = VALS + (size_t)i * STRIDE;
        if (v[24] != 0.0) fl = 1;
        if (v[23] == 0.0) continue;
        for (int q = 0; q < NQ; ++q) {
            double c = __dadd_rn(cnt[q], 1.0);
            double d = __dsub_rn(v[q], mean[q]);
            mean[q] = __dadd_rn(mean[q], __ddiv_rn(d, c));
            m2[q] = __dadd_rn(m2[q], __dmul_rn(d, __dsub_rn(v[q], mean[q])));
            cnt[q] = c;
        }
    }
    for (int q = 0; q < NQ; ++q) {
        OUT_AGG[q * 3] = cnt[q];
        OUT_AGG[q * 3 + 1] = mean[q];
        OUT_AGG[q * 3 + 2] = m2[q];
    }
    OUT_FLAG[0] = fl;
}
extern "C" __global__ void bc_settleB_256(const double* VALS, double* OUT_AGG, unsigned char* OUT_FLAG, int n)
{ settleB_core(VALS, OUT_AGG, OUT_FLAG, n); }
extern "C" __global__ void bc_settleB_1024(const double* VALS, double* OUT_AGG, unsigned char* OUT_FLAG, int n)
{ settleB_core(VALS, OUT_AGG, OUT_FLAG, n); }
extern "C" __global__ void bc_settleB_4096(const double* VALS, double* OUT_AGG, unsigned char* OUT_FLAG, int n)
{ settleB_core(VALS, OUT_AGG, OUT_FLAG, n); }
extern "C" __global__ void bc_settleB_16384(const double* VALS, double* OUT_AGG, unsigned char* OUT_FLAG, int n)
{ settleB_core(VALS, OUT_AGG, OUT_FLAG, n); }
"""


class Pass1V2:
    """pass-1 v2 device kernel (noise + sector + full syndrome + accept)."""

    def __init__(self, T: dict):
        self.T = T
        self.funcs = None
        self._gstate: dict = {}  # capacity → graphed-launch state (static buffers)
        # successful graph-path replay count (a pure counter; the bench footer proves the graph really ran)
        self._graph_replays = 0

    def _compile(self):
        from . import engine_cache
        from .nvrtc_engine import _Channel

        ch = _Channel.get()
        base = (_CUDA_V2
                .replace("@BLOCK@", str(BLOCK))
                .replace("@SYNW@", str(SYN_W))
                .replace("@NCAT@", str(len(self.T["cat"]["thresholds"])))
                .replace("@MAXF@", str(MAX_FIRES))
                .replace("@SECDIM@", str(SEC_DIM))
                .replace("@STREAMRNG@", str(STREAM_RNG)))
        marker = 'extern "C" __global__'
        idx = base.index(marker)
        head, body = base[:idx], base[idx:]
        src = head + "\n".join(body.replace("@BATCH@", str(b)) for b in BATCH_INSTANCES)
        # Startup-window compression, piece 3 (kernel artifacts on engine_cache, following the
        # NvrtcProgram precedent): hit → the precompiled image loads via cuModuleLoadData with no
        # NVRTC compile; miss → NVRTC compile + persist. Key = engine revision + arch +
        # generated-source sha (kernel_artifact_key; the source is baked from BLOCK/BATCH/NCAT etc.,
        # any change → new key, automatic rebuild); a cache directory without the key = miss + rebuild.
        image = (engine_cache.load_kernel_artifact(src, ch.arch_bin)
                 if engine_cache.enabled() else None)
        if image is not None:
            self.funcs = ch.load_artifact(image[0], "bc_pass1v2")[1]
        else:
            _, self.funcs, blob, kind = ch.compile(src, "bc_pass1v2")
            if engine_cache.enabled():
                engine_cache.save_kernel_artifact(src, ch.arch_bin, blob, kind)
        self.channel = ch

    def run(self, seed: int, gid0: int, n: int, graph: bool = False):
        import torch

        if self.funcs is None:
            self._compile()
        if graph:
            # Guardrail: the graph template's grid/static buffers are baked to the captured
            # capacity cap; when n > max(BATCH_INSTANCES) the cap clamps to 16384 and the grid
            # does not grow with n -- the tail shots would not be executed by the graph → hard-blocked at the entry. Block only; no template widening here. The per-launch path computes the grid from the real n and is unaffected.
            cap_max = max(BATCH_INSTANCES)
            if n > cap_max:
                raise ValueError(
                    f"n={n} exceeds the pass1 graph-template cap {cap_max},"
                    f"widen the BATCH_INSTANCES template first (currently {BATCH_INSTANCES})")
            # capture/replay failures propagate directly (no permanent eager fallback)
            return self._run_graph(seed, gid0, n)
        cat = self.T["cat"]
        seed &= 0xFFFFFFFFFFFFFFFF
        dev = "cuda"
        if not hasattr(self, "_t"):
            t = {
                "th": torch.from_numpy(np.ascontiguousarray(cat["thresholds"].view(np.int64))).to(dev),
                "off": torch.from_numpy(np.ascontiguousarray(cat["offsets"].astype(np.int32))).to(dev),
                "cnt": torch.from_numpy(np.ascontiguousarray(cat["counts"].astype(np.int32))).to(dev),
                "syn": torch.from_numpy(np.ascontiguousarray(self.T["syn_rows"].view(np.int64))).to(dev),
                "s0": torch.from_numpy(np.ascontiguousarray(self.T["syn0"].view(np.int64))).to(dev),
                "m": torch.from_numpy(np.ascontiguousarray(self.T["m_rows"].view(np.int64))).to(dev),
                "acc": torch.from_numpy(np.ascontiguousarray(self.T["accmask"].view(np.int64))).to(dev),
            }
            self._t = t
        batch = min((b for b in BATCH_INSTANCES if b >= n), default=BATCH_INSTANCES[-1])
        grid = (n + BLOCK - 1) // BLOCK
        out = {
            "act": torch.zeros(n * MAX_FIRES, dtype=torch.int32, device=dev),
            "nf": torch.zeros(n, dtype=torch.int32, device=dev),
            "syn": torch.zeros(n * SYN_W, dtype=torch.int64, device=dev),
            "sec": torch.zeros(n * 2, dtype=torch.int64, device=dev),
            "acc": torch.zeros(n, dtype=torch.uint8, device=dev),
        }
        args = [
            ctypes.c_void_p(int(self._t["th"].data_ptr())),
            ctypes.c_void_p(int(self._t["off"].data_ptr())),
            ctypes.c_void_p(int(self._t["cnt"].data_ptr())),
            ctypes.c_void_p(int(self._t["syn"].data_ptr())),
            ctypes.c_void_p(int(self._t["s0"].data_ptr())),
            ctypes.c_void_p(int(self._t["m"].data_ptr())),
            ctypes.c_void_p(int(self._t["acc"].data_ptr())),
            ctypes.c_void_p(int(out["act"].data_ptr())),
            ctypes.c_void_p(int(out["nf"].data_ptr())),
            ctypes.c_void_p(int(out["syn"].data_ptr())),
            ctypes.c_void_p(int(out["sec"].data_ptr())),
            ctypes.c_void_p(int(out["acc"].data_ptr())),
            ctypes.c_uint64(seed),
            ctypes.c_uint64(int(gid0)),
            ctypes.c_int(n),
        ]
        t0 = time.perf_counter()
        self.channel.launch(self.funcs[batch], grid, BLOCK, args)
        device_sync()          # mutually exclusive with capture windows (still a device-level sync)
        ks = time.perf_counter() - t0
        return {
            "actions": out["act"].cpu().numpy().view(np.uint32).reshape(n, MAX_FIRES),
            "n_fires": out["nf"].cpu().numpy().view(np.uint32),
            "syndrome": out["syn"].cpu().numpy().view(np.uint64).reshape(n, SYN_W),
            "sector": out["sec"].cpu().numpy().view(np.uint64).reshape(n, 2),
            "accept": out["acc"].cpu().numpy(),
            "kernel_seconds": ks,
        }

    # ------------------------------------------------- CUDA Graph path
    def _graph_state(self, cap: int) -> dict:
        """Graphed-launch state for one batch-template capacity: static output buffers + pinned readback mirrors.

        Graph body = [OUT_ACT memset (the sole partially-written buffer, matching torch.zeros
        semantics) → kernel (capacity grid; the extra threads early-exit on tid>=n when n <
        capacity) → 5 fixed-length D2H]. seed/gid0/n update in place via SetParams per replay; replays go to the legacy default stream."""
        import torch

        from .cuda_graph import GraphSeq, Launch

        dev = "cuda"
        t = self._t  # table pointers stay resident across replays (built before the graph path runs)
        outd = {
            "act": torch.zeros(cap * MAX_FIRES, dtype=torch.int32, device=dev),
            "nf": torch.zeros(cap, dtype=torch.int32, device=dev),
            "syn": torch.zeros(cap * SYN_W, dtype=torch.int64, device=dev),
            "sec": torch.zeros(cap * 2, dtype=torch.int64, device=dev),
            "acc": torch.zeros(cap, dtype=torch.uint8, device=dev),
        }
        pin = {
            "act": torch.empty(cap * MAX_FIRES, dtype=torch.int32, pin_memory=True),
            "nf": torch.empty(cap, dtype=torch.int32, pin_memory=True),
            "syn": torch.empty(cap * SYN_W, dtype=torch.int64, pin_memory=True),
            "sec": torch.empty(cap * 2, dtype=torch.int64, pin_memory=True),
            "acc": torch.empty(cap, dtype=torch.uint8, pin_memory=True),
        }
        args = [
            ctypes.c_void_p(int(t["th"].data_ptr())),
            ctypes.c_void_p(int(t["off"].data_ptr())),
            ctypes.c_void_p(int(t["cnt"].data_ptr())),
            ctypes.c_void_p(int(t["syn"].data_ptr())),
            ctypes.c_void_p(int(t["s0"].data_ptr())),
            ctypes.c_void_p(int(t["m"].data_ptr())),
            ctypes.c_void_p(int(t["acc"].data_ptr())),
            ctypes.c_void_p(int(outd["act"].data_ptr())),
            ctypes.c_void_p(int(outd["nf"].data_ptr())),
            ctypes.c_void_p(int(outd["syn"].data_ptr())),
            ctypes.c_void_p(int(outd["sec"].data_ptr())),
            ctypes.c_void_p(int(outd["acc"].data_ptr())),
            ctypes.c_uint64(1),        # seed (updated per replay)
            ctypes.c_uint64(0),        # gid0 (updated per replay)
            ctypes.c_int(1),           # n (updated per replay)
        ]
        L0 = Launch(self.funcs[cap], (cap + BLOCK - 1) // BLOCK, BLOCK, args)
        ch = self.channel
        act_ptr = ctypes.c_void_p(int(outd["act"].data_ptr()))
        act_bytes = ctypes.c_size_t(outd["act"].numel() * 4)  # int32

        def pre(sh):
            # OUT_ACT is the sole partially-written buffer: the graph-leading memset zeroes it
            # (matching torch.zeros semantics; zero_() must not be used -- that is a torch fill kernel node and breaks the node mapping)
            rc = ch.cu.cuMemsetD8Async(act_ptr, ctypes.c_int(0), act_bytes, sh)
            if rc != 0:
                raise RuntimeError(f"pass1v2 memset rc={rc}")

        def post(_sh):
            for k in ("act", "nf", "syn", "sec", "acc"):
                pin[k].copy_(outd[k], non_blocking=True)

        seq = GraphSeq(f"bc_pass1v2_{cap}").capture([L0], pre=pre, post=post)
        return {"out": outd, "pin": pin, "seq": seq}

    def _run_graph(self, seed: int, gid0: int, n: int):
        import torch

        if not hasattr(self, "_t"):
            self.run(seed, gid0, min(n, BATCH_INSTANCES[0]), graph=False)  # builds the tables
        cap = min((b for b in BATCH_INSTANCES if b >= n), default=BATCH_INSTANCES[-1])
        st = self._gstate.get(cap)
        if st is None:
            st = self._gstate[cap] = self._graph_state(cap)
        t0 = time.perf_counter()
        st["seq"].replay({0: [(12, seed & 0xFFFFFFFFFFFFFFFF), (13, int(gid0)), (14, n)]})
        self._graph_replays += 1          # counted only after a successful replay
        device_sync()          # mutually exclusive with capture windows
        ks = time.perf_counter() - t0
        pin = st["pin"]
        return {
            "actions": (pin["act"].numpy()[: n * MAX_FIRES].copy()
                        .view(np.uint32).reshape(n, MAX_FIRES)),
            "n_fires": pin["nf"].numpy()[:n].copy().view(np.uint32),
            "syndrome": (pin["syn"].numpy()[: n * SYN_W].copy()
                         .view(np.uint64).reshape(n, SYN_W)),
            "sector": pin["sec"].numpy()[: 2 * n].copy().view(np.uint64).reshape(n, 2),
            "accept": pin["acc"].numpy()[:n].copy(),
            "kernel_seconds": ks,
        }


class Settle:
    """Device-side settlement over the query engine's OUTS buffer.

    Phase A (one thread/shot) materialises the 23 per-shot contributions into
    VALS; phase B (single thread) replays a strictly sequential Chan merge.
    Only NQ*3 aggregate doubles + 1 flag byte cross back per batch."""

    NQ = 23
    STRIDE = 25
    NAMES = (["acc", "fid"] + [f"mom{r}" for r in range(10)]
             + ["kappa"] + [f"ring{r}" for r in range(10)])

    def __init__(self):
        self.funcs = None
        self._buf = None  # static buffer of the per-launch path (single slot; capacity key = the historical max n)

    def _buffers(self, n: int) -> dict:
        """Per-launch static buffers (modeled on Pass1V2._graph_state): a single-slot
        cache keyed by capacity = the historical max n, rebuilt only when n exceeds the current
        capacity. vals (n*STRIDE doubles) + aggflag (553B uint8 = the 69 agg doubles in front |
        1 flag byte at the tail; two pointer slices feed the kernel directly -- launch-argument
        count/order/types unchanged; the 256-aligned base keeps the double segment 8-byte aligned)
        + pin (a 553B pinned mirror, one D2H). Reuse without re-zeroing: settleA fully rewrites
        the vals rows [0,n) every time and settleB (single thread) fully rewrites the 69 agg
        doubles and the flag byte every time, so the bytes read back are bitwise-identical to fresh torch.zeros + two .cpu() per call."""
        import torch

        st = self._buf
        if st is not None and n <= st["cap"]:
            return st
        nagg = self.NQ * 3 * 8
        st = {
            "cap": n,
            "vals": torch.zeros(n * self.STRIDE, dtype=torch.float64, device="cuda"),
            "aggflag": torch.zeros(nagg + 1, dtype=torch.uint8, device="cuda"),
            "pin": torch.empty(nagg + 1, dtype=torch.uint8, pin_memory=True),
        }
        self._buf = st
        return st

    def _compile(self):
        import ctypes

        from . import engine_cache
        from .nvrtc_engine import _Channel, BATCH_INSTANCES

        ch = _Channel.get()
        base = _CUDA_SETTLE.replace("@BLOCK@", str(BLOCK))
        markerB = 'extern "C" __global__ void __launch_bounds__'
        markerCore = '__device__ __forceinline__ void settleB_core'
        iA = base.index(markerB)
        iCore = base.index(markerCore)
        head = base[:iA]
        bodyA = base[iA:iCore]  # phase A: contains @BATCH@, instantiate per width
        tailB = base[iCore:]    # settleB_core + phase B aliases: emit once
        src = head + "\n".join(bodyA.replace("@BATCH@", str(b)) for b in BATCH_INSTANCES) + tailB
        # Startup-window compression, piece 3 (same as Pass1V2._compile): kernel artifacts on
        # engine_cache -- hit → cuModuleLoadData with no NVRTC compile; miss → NVRTC
        # compile + persist; key = engine revision + arch + source sha; a cache directory
        # without the key = miss + rebuild. The settleB aliases still live in
        # the same module; both hit/miss paths fetch them via module cuModuleGetFunction, so funcs_b is the same on both paths.
        image = (engine_cache.load_kernel_artifact(src, ch.arch_bin)
                 if engine_cache.enabled() else None)
        if image is not None:
            module, funcs = ch.load_artifact(image[0], "bc_settleA")
        else:
            module, funcs, blob, kind = ch.compile(src, "bc_settleA")
            if engine_cache.enabled():
                engine_cache.save_kernel_artifact(src, ch.arch_bin, blob, kind)
        funcs_b = {}
        for batch in BATCH_INSTANCES:
            fn = ctypes.c_void_p()
            rc = ch.cu.cuModuleGetFunction(
                ctypes.byref(fn), module, f"bc_settleB_{batch}".encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction(bc_settleB_{batch}) rc={rc}")
            funcs_b[batch] = fn
        self.funcs, self.funcs_b, self.channel = funcs, funcs_b, ch

    def run(self, outs_tensor, n: int, fid_shift: int = 0):
        """outs_tensor = the engine's device int64 tensor (13*5*n, [q][c][shot]);
        fid_shift = traced_count (slot-1 power shift for target_success);
        returns {quantity -> (count, mean, M2)} + flag + skipped count.

        Always per-launch (config.driver.SETTLE_GRAPH=False; there is no graphed branch)."""
        if self.funcs is None:
            self._compile()
        batch = min((b for b in BATCH_INSTANCES if b >= n), default=BATCH_INSTANCES[-1])
        grid = (n + BLOCK - 1) // BLOCK
        st = self._buffers(n)  # static-buffer reuse (no per-chunk allocation/zeroing)
        nagg = self.NQ * 3 * 8
        aggflag = st["aggflag"]
        argsA = [
            ctypes.c_void_p(int(outs_tensor.data_ptr())),
            ctypes.c_void_p(int(st["vals"].data_ptr())),
            ctypes.c_int(n),
            ctypes.c_int(int(fid_shift)),
        ]
        argsB = [
            ctypes.c_void_p(int(st["vals"].data_ptr())),
            ctypes.c_void_p(int(aggflag.data_ptr())),            # agg:69 double
            ctypes.c_void_p(int(aggflag.data_ptr()) + nagg),     # flag: 1 trailing byte
            ctypes.c_int(n),
        ]
        t0 = time.perf_counter()
        self.channel.launch(self.funcs[batch], grid, BLOCK, argsA)
        self.channel.launch(self.funcs_b[batch], 1, 1, argsB)
        device_sync()          # mutually exclusive with capture windows
        ks = time.perf_counter() - t0
        # single readback: agg|flag share one pinned buffer -- one copy_(non_blocking)
        # + one synchronize + one .numpy() view split -- the bytes are exactly those of two separate .cpu() calls
        st["pin"].copy_(aggflag, non_blocking=True)
        device_sync()          # mutually exclusive with capture windows (before the readback)
        nb = st["pin"].numpy()
        a = nb[:nagg].view(np.float64).reshape(self.NQ, 3)
        out = {name: (float(a[q, 0]), float(a[q, 1]), float(a[q, 2]))
               for q, name in enumerate(self.NAMES)}
        skipped = float(n) - out["acc"][0]
        return {"agg": out, "flag": int(nb[nagg]),
                "skipped_hist0": skipped, "kernel_seconds": ks,
                "names": list(self.NAMES)}


def settle_host(outs: np.ndarray, n: int, fid_shift: int = 0):
    """Host control path for Settle.run — same IEEE ops in the same strictly
    sequential order (np.ldexp/division exactly rounded; no FMA on either
    side), so the differential is expected bitwise.

    outs = (13, 5, n) int64 numpy (the engine scalars).

    Vectorization-equivalence argument: Phase-1 (per-shot contributions) carries no
    cross-i state -- each row reads only outs[:,:,i]/h[i] and every operation is an
    elementwise exactly-rounded op (int64→f64 astype rounds to nearest-even just like
    float(); division/subtraction/ldexp are the same elementwise ops), so column-wise
    vectorization matches the per-i per-quantity scalars bitwise; Phase-2 (the Chan merge)
    keeps the outer i strictly ordered and vectorizes the inner 23 quantities in one update --
    the 23 recurrences are mutually independent (quantity q only reads/writes cnt/mean/m2[q] and vals[i,q]), so each quantity's op sequence under the i-outer loop (c→d(old mean)→mean→m2(new mean)) matches the per-quantity per-i order exactly; IEEE bitwise-identical."""
    h = np.ldexp(outs[12, 0].astype(np.float64), outs[12, 4])
    good = h != 0.0
    imag_any = np.zeros(n, bool)
    for q in range(13):
        imag_any |= (outs[q, 1] != 0) | (outs[q, 2] != 0) | (outs[q, 3] != 0)
    vals = np.zeros((n, Settle.STRIDE), np.float64)
    # Phase-1 vectorized by column; the transient inf/nan of h==0 rows is then zeroed row-wise, like the scalar version's continue
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        acc = np.ldexp(outs[0, 0].astype(np.float64), outs[0, 4]) / h
        fid = np.ldexp(outs[1, 0].astype(np.float64), outs[1, 4] + fid_shift) / h
        mom = np.ldexp(outs[2:12, 0].astype(np.float64), outs[2:12, 4]) / h
        vals[:, 0] = acc
        vals[:, 1] = fid
        vals[:, 2:12] = mom.T
        vals[:, 12] = acc != 0.0
        vals[:, 13:23] = (acc[:, None] - mom.T) / 2.0
    vals[~good] = 0.0
    vals[:, 23] = good
    vals[:, 24] = imag_any
    # Phase-2 Chan merge: the outer i stays strictly ordered, the inner 23 quantities vectorize at once (equivalence above);
    # errstate silences inf/nan noise (values unchanged)
    cnt = np.zeros(Settle.NQ, np.float64)
    mean = np.zeros(Settle.NQ, np.float64)
    m2 = np.zeros(Settle.NQ, np.float64)
    with np.errstate(all="ignore"):
        for i in range(n):
            if not good[i]:
                continue
            v = vals[i, : Settle.NQ]
            c = cnt + 1.0
            d = v - mean
            mean = mean + d / c
            m2 = m2 + d * (v - mean)
            cnt = c
    out = {name: (float(cnt[q]), float(mean[q]), float(m2[q]))
           for q, name in enumerate(Settle.NAMES)}
    skipped = float(n) - out["acc"][0]
    flag = int(imag_any.any())
    return {"agg": out, "flag": flag, "skipped_hist0": skipped,
            "names": list(Settle.NAMES)}
