# -*- coding: utf-8 -*-
"""New-sampler pass-1 prescreen under the Philox convention (device kernel + same-algorithm CPU control path).

Convention (the Philox recipe of the CUDA sampler of magna PR #5,
https://github.com/itpyi/magna/pull/5):
- Random stream = Philox4x32-10 with counters addressed by **global shot ID**: the draw of noise
  category c = philox(counter=(c, 0, gid_lo, gid_hi), key=(seed_lo, seed_hi)) -- a pure function
  of (seed, gid, c); batch size / chunking / restarts never change a shot's noise draws;
- Noise model (exported from the native task and verified against it): 12513 unconditional
  uniform-category noise bit sites; category c fires with rational probability p_c (64-bit
  fixed-point threshold) and picks one of n_c actions uniformly (action interval [off_c, off_c + n_c)); total expected fires over all categories ≈ 12.503/shot;
- Prescreen (fused_noise): one shot per thread -- per-category draws → the fired action's GF(2) contribution
  is XOR-ed into the per-shot accumulator (4×u64 prescreen syndrome words; rows = single-action
  differential extraction by the native oracle, folding the "frame XOR → layer≤3 acc_idx detector"
  linear chain into one step -- explicit XOR of full-width X/Z frame words is a product of the pass-3 acceptance sweep, not materialized here as it has no consumer); nonzero syndrome = reject;
- The production pass-1 is twopass_gpu.Pass1V2; this module provides the Philox/mt19937 shared machinery
  and the category tables;
- Not bitwise-identical to the CPU sampler's stream (MT): it is a different random stream.

Numerics convention (as in magna PR #5, no draw may fail on coefficient size): this module only produces bits/integers, with no Z[ω]
alignment or floating-point conversion, so no value-level instant-blast path exists; the category draw is a 64-bit fixed-point threshold comparison with no exponent alignment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# ---- Philox4x32-10 (Random123 constants; one implementation shared by host/device) ----
_M0 = np.uint32(0xD2511F53)
_M1 = np.uint32(0xCD9E8D57)
_W0 = np.uint32(0x9E3779B9)
_W1 = np.uint32(0xBB67AE85)
# int mirrors of the same constants (for the pure-integer scalar path; still derived from the four np scalars above -- never copy the literals)
_M0I = int(_M0)
_M1I = int(_M1)
_W0I = int(_W0)
_W1I = int(_W1)
_M32 = 0xFFFFFFFF
_M64 = 0xFFFFFFFFFFFFFFFF
ROUNDS = 10
MAX_FIRES = 128  # per-shot fired-action cap (Poisson(12.5); P(>128) ~ 1e-30)


def _philox_block(c0, c1, c2, c3, k0, k1):
    """Vectorized Philox4x32-10 over numpy u32 arrays (or scalars).

    Key-bump additions wrap modulo 2^32 by design (Random123); numpy warnings
    are silenced accordingly."""
    m0 = np.uint64(_M0)
    m1 = np.uint64(_M1)
    with np.errstate(over="ignore"):
        return _philox_block_inner_numpy(c0, c1, c2, c3, k0, k1, m0, m1)


def _philox_block_inner_numpy(c0, c1, c2, c3, k0, k1, m0, m1):
    """Numpy-native implementation of the vectorized path (relied upon by philox_pair / pass1v2_host etc.; behavior frozen)."""
    for r in range(ROUNDS):
        if r:
            k0 = np.uint32(np.uint32(k0) + _W0)
            k1 = np.uint32(np.uint32(k1) + _W1)
        p0 = np.uint64(c0) * m0
        p2 = np.uint64(c2) * m1
        hi0 = (p0 >> np.uint64(32)).astype(np.uint32)
        lo0 = (p0 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        hi2 = (p2 >> np.uint64(32)).astype(np.uint32)
        lo2 = (p2 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        c0, c1, c2, c3 = hi2 ^ c1 ^ k0, lo2, hi0 ^ c3 ^ k1, lo0
    return c0, c1, c2, c3


def _philox_block_inner_int(c0, c1, c2, c3, k0, k1, m0, m1):
    """Pure-Python big-integer variant (dedicated to the scalar getrandbits chain): bitwise-identical to the _numpy version.

    Masking mirrors numpy u32/u64 wraparound: key bumps and the p0/p2 products are explicitly & (2^32-1)/(2^64-1);
    after the hi/lo split every quantity is naturally < 2^32, XOR carries nothing, so no further masking is needed."""
    for r in range(ROUNDS):
        if r:  # round 0 skips the bump, matching the numpy version
            k0 = (k0 + _W0I) & _M32
            k1 = (k1 + _W1I) & _M32
        p0 = (c0 * m0) & _M64  # u32*u32 < 2^64; the mask is redundant insurance
        p2 = (c2 * m1) & _M64
        hi0 = p0 >> 32
        lo0 = p0 & _M32
        hi2 = p2 >> 32
        lo2 = p2 & _M32
        c0, c1, c2, c3 = hi2 ^ c1 ^ k0, lo2, hi0 ^ c3 ^ k1, lo0
    return c0, c1, c2, c3


def philox_pair(c: int, gids: np.ndarray, seed: int):
    """Counter block for category c and shot IDs gids -> (u_lo, u_hi) u64s."""
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = np.uint32(seed & 0xFFFFFFFF)
    k1 = np.uint32(seed >> 32)
    g = np.asarray(gids, np.uint64)
    c0 = np.full(g.shape, np.uint32(c & 0xFFFFFFFF), np.uint32)
    c1 = np.zeros(g.shape, np.uint32)
    c2 = (g & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c3 = (g >> np.uint64(32)).astype(np.uint32)
    o0, o1, o2, o3 = _philox_block(c0, c1, c2, c3, k0, k1)
    lo = (np.uint64(o0) | (np.uint64(o1) << np.uint64(32)))
    hi = (np.uint64(o2) | (np.uint64(o3) << np.uint64(32)))
    return lo, hi


# ---- category model ------------------------------------------------------------
def load_categories(path: Path = None) -> dict:
    """Per-category (threshold u64, action offset, count) from the extractor cache."""
    if path is None:
        from route2production_gpu.config import defaults as D
        from route2production_gpu.config.driver import relay_asset

        path = relay_asset(D.ASSET_PRESCREEN_ROWS)
    z = np.load(path)
    return {
        "thresholds": z["thresholds"].copy(),
        "offsets": z["offsets"].copy(),
        "counts": z["counts"].copy(),
        "syn_rows": z["syn_rows"].copy(),
        "s0": z["s0"].copy(),
        "n_categories": int(z["n_categories"]),
        "n_actions": int(z["n_actions"]),
    }


# ---- mt19937_64 replication (native sample_boundary streams its own
# std::mt19937_64 from ONE hooks.seed() u64; the uniform-ket sector draw takes
# the low bit of successive outputs: sector bit j = temper(state_j) & 1) -------
_MT_MULT = 0x5851F42D4C957F2D
_MT_MASK = 0xFFFFFFFFFFFFFFFF


def mt19937_64_low_bits(seed: int, count: int) -> np.ndarray:
    """First `count` low bits of std::mt19937_64(seed) outputs (count <= 312).

    The standard engine twists before its first output (index starts at n).
    Outputs 0..155 read the initial state (one twist pass); outputs 156..311
    chain into the already-twisted words (two-phase in-place twist).  Verified
    against OEIS A221558 (seed 5489 -> 14514284786278117030, 4620546740167642908)."""
    M = (1 << 64) - 1
    MULT = 0x5851F42D4C957F2D
    MATRIX_A = 0xB5026F5AA96619E9
    UM = 0xFFFFFFFF80000000
    LM = 0x7FFFFFFF
    NN, MM = 312, 156
    count = int(count)
    if count <= 0:
        return np.zeros(0, np.uint8)
    if count > NN:
        raise ValueError("mt19937_64_low_bits supports at most 312 outputs")
    # full state init then the standard in-place twist (two phases)
    mt = [0] * NN
    mt[0] = int(seed) & M
    for i in range(1, NN):
        mt[i] = (MULT * ((mt[i - 1] ^ (mt[i - 1] >> 62)) & M) + i) & M
    for i in range(NN - MM):
        y = (mt[i] & UM) | (mt[i + 1] & LM)
        mt[i] = mt[i + MM] ^ (y >> 1)
        if y & 1:
            mt[i] ^= MATRIX_A
    for i in range(NN - MM, NN - 1):
        y = (mt[i] & UM) | (mt[i + 1] & LM)
        mt[i] = mt[i + MM - NN] ^ (y >> 1)
        if y & 1:
            mt[i] ^= MATRIX_A
    y = (mt[NN - 1] & UM) | (mt[0] & LM)  # last word wraps onto the new mt[0]
    mt[NN - 1] = mt[MM - 1] ^ (y >> 1)
    if y & 1:
        mt[NN - 1] ^= MATRIX_A
    out = np.zeros(count, np.uint8)
    for j in range(count):
        y2 = mt[j]
        y2 ^= (y2 >> 29) & 0x5555555555555555
        y2 = (y2 ^ ((y2 << 17) & 0x71D67FFFEDA60000)) & M
        y2 = (y2 ^ ((y2 << 37) & 0xFFF7EEE000000000)) & M
        y2 ^= y2 >> 43
        out[j] = y2 & 1
    return out


class PhiloxRng:
    """Deterministic Philox-backed rng for the native pass-3 replay.

    The native consumes randomness ONLY via rng.getrandbits(64) (execution
    hooks); call i returns Philox counter (STREAM_RNG, i, gid_lo, gid_hi)
    keyed by (seed).  Feeding this to sample_file_execution_capture makes the
    whole trajectory (sector + marginal words) a pure function of (seed, gid)
    — the same stream the pass-1 kernel replicates for the noise draw and the
    sector (mt19937_64 of call #0)."""

    STREAM_RNG = 0x52524E47  # "RRNG"

    def __init__(self, seed: int, gid: int):
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.gid = int(gid) & 0xFFFFFFFFFFFFFFFF
        self._i = 0
        self.calls = 0

    def getrandbits(self, k: int) -> int:
        assert k == 64, f"native requested getrandbits({k}); only 64 expected"
        # counter = (STREAM_RNG + i, 0, gid_lo, gid_hi), key = (seed_lo, seed_hi)
        lo2, _ = _philox_call_index(self.STREAM_RNG, self._i, self.gid, self.seed)
        self._i += 1
        self.calls += 1
        return int(lo2)


def _philox_call_index(c_base: int, i: int, gid: int, seed: int):
    """Philox block with counter (c_base + i, 0, gid_lo, gid_hi).

    The scalar path is a pure-integer implementation of the counter/key construction, with (lo, hi)
    int outputs; sole caller = PhiloxRng.getrandbits."""
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    gid = int(gid) & 0xFFFFFFFFFFFFFFFF  # the caller (PhiloxRng) already masks to 64 bits
    k0 = seed & _M32
    k1 = seed >> 32
    c0 = (int(c_base) + int(i)) & _M32
    c1 = 0
    c2 = gid & _M32
    c3 = gid >> 32
    o0, o1, o2, o3 = _philox_block_inner_int(c0, c1, c2, c3, k0, k1, _M0I, _M1I)
    lo = o0 | (o1 << 32)
    hi = o2 | (o3 << 32)
    return lo, hi
