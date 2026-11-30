# -*- coding: utf-8 -*-
"""Batch GPU OSD-CS decoding for the 42 subproblems (the single route2production_gpu route;
the production subset of the authors' GPU development code).

Production path (the only one): OsdGpu.decode_groups_async (a whole-batch CPU/GPU async pipeline,
_ASYNC_SLOTS full-chunk CUDA graphs per geometry) -> the graph body _decode_chunk_graph_body:
native GE (ge_micro.ge_elim_res_v10f, W<=159) -> the T transpose (_t_build2_v2_kernel) ->
the fused Mv/x0 packing (_mv_pack_kernel/_w_osd0_kernel) -> np column compaction (_np_compact_kernel) ->
candidate scans (the popc single/pair candidate kernels) -> the minfirst fused kernel; out of graph,
_async_prefetch/_async_finalize do tie refinement and reconstruction on the osd_tie_dev device
kernel; decode_group/decode() take only the same graph body synchronously (B==0 groups or unmet decode_groups_async preconditions).

Not included in this package: OSD-side and GE-side env switches
(fixed at their zero-effect env values or the values production ran with, see config/decode.py),
an eager _decode_chunk, fixed schedules build_schedule/fixed_order_reduce, a W>159
fallback (W<=159 is asserted), the forward-GE / v11 / tscan / wpi arms, tie vectorization / sync-free /
async packing / finalizer threads / in-graph finalize / VRAM-adaptive arms, phase profiling, self-checks/smoke/CLI.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import scipy.sparse as sp
import torch
import triton
import triton.language as tl

from route2production_gpu.config import defaults as D
from route2production_gpu.seam.gpu_driver.cuda_graph import capture_locked, device_sync


def pack_rows(Hb: np.ndarray) -> np.ndarray:
    """(R,C) bool -> (R, wc+1) int64. Column c -> word c//64 bit(c%64), LSB first;
    the last word W-1 is the syndrome word, zeroed here and filled with random words at batch time."""
    R, C = Hb.shape
    wc = (C + 63) // 64
    pad = np.zeros((R, wc * 64), dtype=bool)
    pad[:, :C] = Hb
    u8 = np.packbits(pad, axis=1, bitorder="little")      # (R, wc*8)
    M0 = np.zeros((R, wc + 1), dtype=np.int64)
    M0[:, :wc] = u8.view("<i8")
    return M0


def unpack_words(M: np.ndarray, C: int) -> np.ndarray:
    """Inverse of pack_rows: (R,>=wc) int64 -> (R,C) bool."""
    R = M.shape[0]
    wc = (C + 63) // 64
    bits = ((M[:, :wc, None] >> np.arange(64, dtype=np.int64)[None, None, :]) & np.int64(1)) != 0
    return bits.reshape(R, wc * 64)[:, :C]


OSD_ORDER_DEFAULT = D.OSD_ORDER
KIND_SAME, KIND_AUG, KIND_FORCED = "same", "aug", "forced"


_GE_THREADS = D.OSD_GE_THREADS
_GE_NATIVE_CHK = D.OSD_GE_NATIVE_CHK
_GE_NATIVE_MOD = None                          # native-module lazy-load cache


_ASYNC_SLOTS = D.OSD_ASYNC_SLOTS
_ASYNC_FALLBACKS = 0                            # decode_groups_async fallback count (runner gate monitoring)


_TB2_V2_GW = D.OSD_TB2_V2_GW      # v2 word-group width
_TB2_RWS = D.OSD_TB2_RWS
_TB2_V2_WARPS = D.OSD_TB2_V2_WARPS

_CAND_POPC_KERNEL = None                 # bound in the try below when triton is available
_tl_popc = None
try:
    from triton.language.extra.cuda import libdevice as _tl_ld
    _tl_popc = _tl_ld.popc
except Exception:                                    # no libdevice: enabling the flag errors out
    _tl_popc = None


_CAND_DEV_CAP = D.OSD_CAND_DEV_CAP
_CAND_DEV_FALLBACKS = 0                        # pathological over-bucket fallback count (runner gate monitoring)


_TIE_DEV_FALLBACKS = 0                            # over-bucket fallback count (runner gate monitoring)
_TIE_DEV_LAUNCHES = 0                             # kernel launch count (the gate proves real activation)


def _npcols_dtype(n: int):
    """with _NPC_INT16 on and a safe value range (n <= 32767, the int16
    max 32767 >= n-1) -> torch.int16; otherwise int64 (the live arm). Consumers widen explicitly
    back to int64 (exact values, no information loss)."""
    return torch.int64


def _load_ge_native():
    """The native GE module (ge_micro). Single route: built via the seam.decode_seam bootstrap and
    injected into this module's _GE_NATIVE_MOD; raises if not injected (no lazy build, no Windows MSVC branch)."""
    if _GE_NATIVE_MOD is None:
        raise RuntimeError("ge_micro native module not injected: must be bootstrap-built via seam.decode_seam")
    return _GE_NATIVE_MOD


_GRAPH_BMAX = D.OSD_GRAPH_BMAX  # default graph fixed size (= the production chunk_rows;
_GRAPH_POOLS: dict = {}                         # (geo, bmax) -> static buffer pools
_GRAPH_RECS: dict = {}                          # (geometry key, bmax, ...) -> {"graph", ...}
_ASYNC_RECS: dict = {}


def _active_bmax() -> int:
    """The active pool/graph capacity family = _GRAPH_BMAX (256, a constant).
    The chunk split and the use_graph decision in decode()/decode_groups_async both consume this value
    (a chunk = a row split; capacity changes alter no per-row arithmetic -> bitwise-unchanged output)."""
    return _GRAPH_BMAX


def _new_graph_pool(geo, dev, bmax: int | None = None) -> dict:
    """Per-geometry static buffer pool: input llr/syn (bmax rows, zero-initialized -- the zero-padded
    rows of remainder chunks stay replay-deterministic) + per-shape constants M0/cls/wlog (contents
    refreshed before replay, pointers fixed) + the large workspace A/T/used/piv_col (fully overwritten
    by the graph body each replay; intermediates live in the graph-private pool during capture, kept alive via the state reference; bmax = pool capacity, < 256 under the item-7 adaptive chunk shrink, default 256)."""
    m, W, rw, n, C, order = geo
    B = _GRAPH_BMAX if bmax is None else int(bmax)
    P = {
        "geo": geo, "cur_shape": None, "bmax": B,
        "llr": torch.zeros(B, n, dtype=torch.float64, device=dev),
        "syn": torch.zeros(B, m, dtype=torch.uint8, device=dev),
        "M0": torch.zeros(m, W, dtype=torch.int64, device=dev),
        "cls": torch.zeros(n, dtype=torch.int64, device=dev),
        "wlog": torch.zeros(C, dtype=torch.float64, device=dev),
        "A": torch.zeros(B, m, W, dtype=torch.int64, device=dev),
        "T": torch.zeros(B, n, rw, dtype=torch.int64, device=dev),
        "used": torch.zeros(B, m, dtype=torch.bool, device=dev),
        "piv_col": torch.zeros(B, m, dtype=torch.int64, device=dev),
        # static buffer for the near-tie flag (written at the graph-body tail, one small host-side D2H read; 256B)
        "tie_flag": torch.zeros(B, dtype=torch.bool, device=dev),
    }
    return P


@triton.jit
def _popc32_swar_tl(y):
    """int32 pure-arithmetic bit-trick popcount (same formula as osd_exp_cand2._popc32_swar; the
        sign pollution is cleared stage by stage with & masks; byte sums <= 32, so the low 32 bits after *0x01010101 keep bit31=0)."""
    y = y - ((y >> 1) & 0x55555555)
    y = (y & 0x33333333) + ((y >> 2) & 0x33333333)
    y = (y + (y >> 4)) & 0x0F0F0F0F
    return (y * 0x01010101) >> 24


@triton.jit(do_not_specialize=["m", "W", "sa", "n", "rw", "NG"])
def _t_build2_v2_kernel(A_ptr, T_ptr, m, W, sa, n, rw, NG,
                        GW: tl.constexpr, RLS: tl.constexpr):
    """t_build2 repacked v2 kernel (the only T transpose kernel): the A (B,m,W) int64 row-bit pack
        -> the T (B,n,rw) int64 column-bit pack, bit r -> bit r&63 of word r//64, rows beyond rw*64
        zero-padded. Layout:
          - launch (see _t_build_launch): GW=8 (a 64B contiguous load segment per row,
            power-of-2 constraint) + num_warps=1 (one 32-thread warp, reductions in warp shuffles,
            no smem round-trips; wide vectors held per thread);
          - output word-block z split + static unrolling: grid=(B, ⌈NG/GW⌉, ⌈rw/RLS⌉),
            program = (b, input word group gg, output word block z) owns GW contiguous input word columns x
            RLS contiguous output words (= the row block [z*RLS*64, (z+1)*RLS*64); row subdomains are
            disjoint -> no duplicated loads, disjoint store domains); RLS is constexpr (the wo loop statically
            unrolled); production rw=8, default RLS=8 -> grid.z=1 (all output words accumulate in registers).
            Launch parameters = the config constants D.OSD_TB2_V2_GW / D.OSD_TB2_RWS / D.OSD_TB2_V2_WARPS.
        wo0+wos >= rw iff the rows it covers >= m (masked loads with other=0); the store mask is
        (c<n) & (wo0+wos<rw); each 64-bit word is reassembled from int32 half-row bit-product sums mod 2^32
        with &0xFFFFFFFF."""
    b = tl.program_id(0)
    gg = tl.program_id(1)
    z = tl.program_id(2)                   # output word-block (row-block) index
    wo0 = z * RLS
    base = A_ptr + b.to(tl.int64) * sa
    r = tl.arange(0, 32)                   # local row index in the row half-block
    s = tl.arange(0, 64)                   # in-word column position (= that group's 64 columns)
    s32 = s % 32                           # shift within the half word (valid for both arms' shifts)
    hi_sel = s >= 32                       # the source bit is in the word's high half
    gj = gg * GW + tl.arange(0, GW)        # input word columns within the group
    gm = gj < NG
    wos = tl.arange(0, RLS)                # local output word index in the block (power of 2)
    acc = tl.zeros((GW, 64, RLS), dtype=tl.int64)
    for wo in range(0, RLS):               # output word (row block) statically unrolled loop
        rows_l = (wo0 + wo) * 64 + r       # row low half (i in [0,32))
        rows_h = rows_l + 32               # row high half (i in [32,64))
        wl = tl.load(base + rows_l.to(tl.int64)[:, None] * W + gj[None, :],
                     mask=(rows_l < m)[:, None] & gm[None, :], other=0)
        wh = tl.load(base + rows_h.to(tl.int64)[:, None] * W + gj[None, :],
                     mask=(rows_h < m)[:, None] & gm[None, :], other=0)
        wll = wl.to(tl.int32)              # word low 32 bits (source s<32)
        wlh = (wl >> 32).to(tl.int32)      # word high 32 bits (source s>=32)
        whl = wh.to(tl.int32)
        whh = (wh >> 32).to(tl.int32)
        bitsl = ((tl.where(hi_sel[None, None, :],
                           wlh[:, :, None], wll[:, :, None])
                  >> s32[None, None, :]) & 1) << r[:, None, None]
        hl = tl.sum(bitsl, 0)              # output word low 32 bits (rows i<32)
        bitsh = ((tl.where(hi_sel[None, None, :],
                           whh[:, :, None], whl[:, :, None])
                  >> s32[None, None, :]) & 1) << r[:, None, None]
        hh = tl.sum(bitsh, 0)              # output word high 32 bits (rows i>=32)
        word = ((hh.to(tl.int64) & 0xFFFFFFFF) << 32) \
            | (hl.to(tl.int64) & 0xFFFFFFFF)
        acc = tl.where((wos == wo)[None, None, :], word[:, :, None], acc)
    c = gj[:, None] * 64 + s[None, :]      # (GW, 64) output column indices within the group
    tl.store(T_ptr + (b.to(tl.int64) * n + c)[:, :, None] * rw
             + (wo0 + wos)[None, None, :], acc,
             mask=(c < n)[:, :, None] & (wo0 + wos < rw)[None, None, :])

def _t_build_launch(A, T, m, W, sa, n, rw, num_warps=4):
    """T_build launch: the repacked v2 kernel _t_build2_v2_kernel with the config launch constants
        (called from the graph body)."""
    B = A.shape[0]
    NG = (n + 63) // 64
    RWS = 1 << (max(1, _TB2_RWS) - 1).bit_length()   # round up to a power of 2
    _t_build2_v2_kernel[(B, triton.cdiv(NG, _TB2_V2_GW),
                         triton.cdiv(max(1, rw), RWS))](
        A, T, m, W, sa, n, rw, NG, GW=_TB2_V2_GW, RLS=RWS,
        num_warps=_TB2_V2_WARPS)

@triton.jit(do_not_specialize=["n", "rw", "C", "kmax"])
def _cand_single_kernel(T_ptr, x0w_ptr, Mv_ptr, wl_ptr, cls_ptr,
                        npcols_ptr, knp_ptr, SW_ptr, n, rw, C, kmax,
                        RW_B: tl.constexpr, BLK: tl.constexpr):
    """Single-flip candidate scan fused kernel (the cand_scan single-flip segment as one kernel; SWAR form):
        grid=(B, ⌈kmax/BLK⌉). Candidate t (a non-pivot slot in π order) -> column cs = np_cols[b,t];
        val = t < k_np[b]; pattern = x0w[b] ^ T[b,cs] (kept in registers, not materialized); weight =
        sum_v popcount(pattern & Mv[b,v]) * w_v (exact integer counting via the class decomposition, same as the torch chain's
        ascending-v f64 accumulation: the first term 0+term ≡ term, IEEE bitwise-identical) + w_log[cls[cs]];
        slots with val=False write +INF (same as torch.where(val, wt, INF)). Output SW (B,kmax)
        f64, bitwise-identical to the torch chain."""
    b = tl.program_id(0)
    t = tl.program_id(1) * BLK + tl.arange(0, BLK)
    tmask = t < kmax
    knp = tl.load(knp_ptr + b)
    val = t < knp
    cs = tl.load(npcols_ptr + b.to(tl.int64) * n + t, mask=tmask,
                 other=0).to(tl.int64)   # explicit widening for the int16 arm (exact values)
    cs0 = tl.where(val, cs, 0)
    offs_w = tl.arange(0, RW_B)
    wmask = offs_w < rw
    x0 = tl.load(x0w_ptr + b.to(tl.int64) * rw + offs_w, mask=wmask,
                 other=0)
    pat = tl.load(T_ptr + (b.to(tl.int64) * n + cs0[:, None]) * rw
                  + offs_w[None, :],
                  mask=tmask[:, None] & wmask[None, :], other=0) \
        ^ x0[None, :]
    acc = tl.zeros((BLK,), dtype=tl.float64)
    for v in range(0, C):                   # class decomposition (ascending v = the torch chain's order)
        mv = tl.load(Mv_ptr + (b.to(tl.int64) * C + v) * rw + offs_w,
                     mask=wmask, other=0)
        q = pat & mv[None, :]
        lo = q.to(tl.int32)
        hi = (q >> 32).to(tl.int32)
        pc = _popc32_swar_tl(lo) + _popc32_swar_tl(hi)
        cnt = tl.sum(pc.to(tl.int64), axis=1)
        wv = tl.load(wl_ptr + v)
        acc += cnt.to(tl.float64) * wv
    wcol = tl.load(wl_ptr + tl.load(cls_ptr + cs0))
    out = tl.where(val, acc + wcol, float("inf"))
    tl.store(SW_ptr + b.to(tl.int64) * kmax + t, out, mask=tmask)

@triton.jit(do_not_specialize=["n", "rw", "C", "kmax"])
def _cand_single_kernel_popc(T_ptr, x0w_ptr, Mv_ptr, wl_ptr, cls_ptr,
                             npcols_ptr, knp_ptr, SW_ptr, n, rw, C, kmax,
                             RW_B: tl.constexpr, BLK: tl.constexpr):
    """C-micro cut 1: the hardware-popcount twin of the kernel above (launched when libdevice popc is available).

        The only difference from the live _cand_single_kernel: the 32-bit popcount switches from pure SWAR arithmetic
        to libdevice popc (__nv_popc -> the single popc.b32 instruction; integer-exact, same value);
        class counts reduce in the int32 domain (<= 8 words x 64 bits = 512 < 2^31 per class, no overflow) before
        converting to int64/f64. The cs/val/pat construction, the ascending-v f64 left fold, and invalid slots' +INF are verbatim identical
        -> the output SW is torch.equal to the live kernel (verified identical on both geometries)."""
    b = tl.program_id(0)
    t = tl.program_id(1) * BLK + tl.arange(0, BLK)
    tmask = t < kmax
    knp = tl.load(knp_ptr + b)
    val = t < knp
    cs = tl.load(npcols_ptr + b.to(tl.int64) * n + t, mask=tmask,
                 other=0).to(tl.int64)   # explicit widening for the int16 arm (exact values)
    cs0 = tl.where(val, cs, 0)
    offs_w = tl.arange(0, RW_B)
    wmask = offs_w < rw
    x0 = tl.load(x0w_ptr + b.to(tl.int64) * rw + offs_w, mask=wmask,
                 other=0)
    pat = tl.load(T_ptr + (b.to(tl.int64) * n + cs0[:, None]) * rw
                  + offs_w[None, :],
                  mask=tmask[:, None] & wmask[None, :], other=0) \
        ^ x0[None, :]
    acc = tl.zeros((BLK,), dtype=tl.float64)
    for v in range(0, C):                   # class decomposition (ascending v = the torch chain's order)
        mv = tl.load(Mv_ptr + (b.to(tl.int64) * C + v) * rw + offs_w,
                     mask=wmask, other=0)
        q = pat & mv[None, :]
        lo = q.to(tl.int32)
        hi = (q >> 32).to(tl.int32)
        pc = _tl_popc(lo) + _tl_popc(hi)    # hardware popc (exact integer)
        cnt = tl.sum(pc, axis=1).to(tl.int64)   # int32-domain reduction, no overflow
        wv = tl.load(wl_ptr + v)
        acc += cnt.to(tl.float64) * wv
    wcol = tl.load(wl_ptr + tl.load(cls_ptr + cs0))
    out = tl.where(val, acc + wcol, float("inf"))
    tl.store(SW_ptr + b.to(tl.int64) * kmax + t, out, mask=tmask)

# With the flag on and libdevice popc available -> bind the twin kernel; otherwise None (call sites fall back to the live kernel).
_CAND_POPC_KERNEL = (_cand_single_kernel_popc
                     if ((_tl_popc is not None)) else None)

@triton.jit(do_not_specialize=["n", "rw", "C", "npair", "OW"])
def _cand_pair_kernel(T_ptr, x0w_ptr, Mv_ptr, wl_ptr, cls_ptr, fo_ptr,
                      fov_ptr, iu_ptr, ju_ptr, PV_ptr, n, rw, C, npair, OW,
                      RW_B: tl.constexpr, BLK: tl.constexpr):
    """Forward-order non-pivot pairwise-combination scan fused kernel (triu row-major order = the vendor's i-outer j-inner
        order, pair p -> (iu[p], ju[p])): pattern = x0w ^ T[b,fo_i] ^ T[b,fo_j];
        weight = sum_v popcount(pattern & Mv[b,v]) * w_v + (w_i + w_j) (the torch chain's same addition parenthesization:
        wq = wi + wj first, then PV = wsum + wq); vpair = fo_valid[iu] &
        fo_valid[ju]; slots with False write +INF. The output PV (B,npair) f64 is
        bitwise-identical to the torch chain."""
    b = tl.program_id(0)
    p = tl.program_id(1) * BLK + tl.arange(0, BLK)
    pmask = p < npair
    iu_ = tl.load(iu_ptr + p, mask=pmask, other=0)
    ju_ = tl.load(ju_ptr + p, mask=pmask, other=0)
    vi = tl.load(fov_ptr + b.to(tl.int64) * OW + iu_, mask=pmask,
                 other=0) != 0
    vj = tl.load(fov_ptr + b.to(tl.int64) * OW + ju_, mask=pmask,
                 other=0) != 0
    vpair = vi & vj
    ci = tl.load(fo_ptr + b.to(tl.int64) * OW + iu_, mask=pmask,
                 other=0).to(tl.int64)   # explicit widening for the int16 arm (exact values)
    cj = tl.load(fo_ptr + b.to(tl.int64) * OW + ju_, mask=pmask,
                 other=0).to(tl.int64)
    offs_w = tl.arange(0, RW_B)
    wmask = offs_w < rw
    x0 = tl.load(x0w_ptr + b.to(tl.int64) * rw + offs_w, mask=wmask,
                 other=0)
    pm2 = pmask[:, None] & wmask[None, :]
    ti = (b.to(tl.int64) * n + ci) * rw
    tj = (b.to(tl.int64) * n + cj) * rw
    pat = tl.load(T_ptr + ti[:, None] + offs_w[None, :], mask=pm2,
                  other=0) \
        ^ tl.load(T_ptr + tj[:, None] + offs_w[None, :], mask=pm2,
                  other=0) \
        ^ x0[None, :]
    acc = tl.zeros((BLK,), dtype=tl.float64)
    for v in range(0, C):
        mv = tl.load(Mv_ptr + (b.to(tl.int64) * C + v) * rw + offs_w,
                     mask=wmask, other=0)
        q = pat & mv[None, :]
        lo = q.to(tl.int32)
        hi = (q >> 32).to(tl.int32)
        pc = _popc32_swar_tl(lo) + _popc32_swar_tl(hi)
        cnt = tl.sum(pc.to(tl.int64), axis=1)
        wv = tl.load(wl_ptr + v)
        acc += cnt.to(tl.float64) * wv
    wi = tl.load(wl_ptr + tl.load(cls_ptr + ci))
    wj = tl.load(wl_ptr + tl.load(cls_ptr + cj))
    out = tl.where(vpair, acc + (wi + wj), float("inf"))
    tl.store(PV_ptr + b.to(tl.int64) * npair + p, out, mask=pmask)

@triton.jit
def _np_compact_kernel(pi_ptr, ispiv_ptr, out_ptr, n, sa,
                       NP_BLOCK: tl.constexpr, OUT16: tl.constexpr = False):
    """np_cols single-CTA-per-row deterministic compaction kernel. grid=(B,): iterate columns in π order; keep = a non-pivot
        π slot (ispiv[pi[r]]==0); an exclusive prefix (tl.cumsum) locates front-segment positions [0,k_np)
        (π order); pivot columns append in column order at [k_np,n); the two segments are disjoint and each position unique -> unique output positions -> no
        atomics -> bitwise-deterministic, bitwise-equal to the t_rank materialization + argsort(stable). NP_BLOCK =
        a power of 2 >= n (5590->8192); one window covers the whole row; the tail segment (slots t>=k_np) is not consumed downstream
        (SW writes INF at val=False / the fo_valid mask; semantics as before).
        sa = the ispiv row stride (production ispiv is the [:, :n] slice of a (B,n+1) tensor, its stride
        n+1 is not intrinsically contiguous -- pass the stride and read the first n columns, removing the .contiguous() full copy; the values read
        are bitwise-equal to the contiguified tensor). OUT16: output elements int16 (value range 0..n-1 < 32768,
        the .to(tl.int16) at the store is exact; consumers widen explicitly back to int64)."""
    row = tl.program_id(0).to(tl.int64)      # one CTA per row (instance)
    base = row * n
    ibase = row * sa                         # ispiv row base (stride sa = n+1)
    offs = tl.arange(0, NP_BLOCK)            # one window covers the whole row (8192 >= 5590)
    valid = offs < n
    pi = tl.load(pi_ptr + base + offs, mask=valid, other=0)
    keep = valid & (tl.load(ispiv_ptr + ibase + pi, mask=valid,
                            other=1) == 0)   # a non-pivot π slot
    ki = keep.to(tl.int32)
    dst = tl.cumsum(ki, 0) - ki              # exclusive prefix -> front-segment position
    val = pi.to(tl.int16) if OUT16 else pi
    tl.store(out_ptr + base + dst, val, mask=keep)
    k_np = tl.sum(ki, 0)
    piv = valid & (tl.load(ispiv_ptr + ibase + offs, mask=valid,
                           other=0) != 0)    # pivot columns (column order)
    pvi = piv.to(tl.int32)
    dst2 = k_np + tl.cumsum(pvi, 0) - pvi    # k_np offset -> tail-segment position
    val2 = offs.to(tl.int16) if OUT16 else offs.to(tl.int64)
    tl.store(out_ptr + base + dst2, val2, mask=piv)

@triton.jit(do_not_specialize=["m", "rw", "C"])
def _mv_pack_kernel(used_ptr, pivcol_ptr, cls_ptr, x0rows_ptr,
                    Mv_ptr, x0w_ptr, cnt_ptr, m, rw, C):
    """Mv/x0w packing + class-count kernel (class dimension parallelized): grid=(B, C+1). Program (b, v):
        v < C -> pack Mv[b,v,:] (bit r = used[b,r] & cls[piv_col[b,r]]==v, bitwise-isomorphic to
        pv_cls==v -- unused rows' sentinel n_cls != v is always false) + cnt[b,v] = sum_r
        bit AND x0_rows (integer-exact = popcount(x0w & Mv[b,v,:]), feeding _w_osd0_kernel's
        direct fold and sparing the 13-popcount chain materialization); v == C -> pack x0w[b,:] (bit r =
        x0_rows[b,r]). Every word fully overwritten, tail bits beyond m zero-padded (same as _pack_bool_rows);
        a packed word = the int64 wraparound of sum_i bit_i<<i = bitwise-equal to _pack_bool_rows."""
    b = tl.program_id(0).to(tl.int64)
    v = tl.program_id(1)
    i = tl.arange(0, 64)
    sh = i.to(tl.int64)
    if v == C:                               # x0 row pack (word-dimension loop)
        for wo in range(0, rw):
            r = wo * 64 + sh
            rm = r < m
            xb = tl.load(x0rows_ptr + b * m + r, mask=rm, other=0) != 0
            tl.store(x0w_ptr + b * rw + wo,
                     tl.sum((xb.to(tl.int64) << sh), 0))
    else:                                    # class-v mask row pack + class count
        cvec = tl.zeros((64,), dtype=tl.int32)
        for wo in range(0, rw):
            r = wo * 64 + sh
            rm = r < m
            usd = tl.load(used_ptr + b * m + r, mask=rm, other=0) != 0
            pv = tl.load(pivcol_ptr + b * m + r, mask=rm, other=0)
            cl = tl.load(cls_ptr + pv, mask=rm & usd, other=-1)
            bit = usd & (cl == v)            # unused row -> usd=0 -> always false (same as the sentinel)
            tl.store(Mv_ptr + (b * C + v) * rw + wo,
                     tl.sum((bit.to(tl.int64) << sh), 0))
            xr = tl.load(x0rows_ptr + b * m + r, mask=rm, other=0) != 0
            cvec += (bit & xr).to(tl.int32)
        tl.store(cnt_ptr + b * C + v, tl.sum(cvec, 0))

@triton.jit(do_not_specialize=["C"])
def _w_osd0_kernel(cnt_ptr, wl_ptr, out_ptr, C):
    """w_osd0 fold kernel: grid=(B,). acc = cnt[b,0]*wl[0] (= the eager wsum's first term,
        including the -0.0 bit pattern), then ascending v: acc += cnt[b,v]*wl[v] -- the same arithmetic order and operations as the eager wsum's
        "term if acc is None else acc + term" (f64 multiply/add),
        IEEE bitwise-identical; cnt is _mv_pack_kernel's integer-exact class count -> the decision columns
        (the best_w initial value / winner comparisons) and margin are all protected (zero diff, better than the earlier 1ulp precedent)."""
    b = tl.program_id(0)
    acc = tl.load(cnt_ptr + b * C + 0).to(tl.float64) \
        * tl.load(wl_ptr + 0)
    for v in range(1, C):
        acc += tl.load(cnt_ptr + b * C + v).to(tl.float64) \
            * tl.load(wl_ptr + v)
    tl.store(out_ptr + b, acc)

@triton.jit
def _cand_dev_count_kernel(sw_ptr, pv_ptr, vm_ptr, ntt_ptr, npp_ptr,
                           kmax, npair, vs,
                           NPB_S: tl.constexpr, NPB_P: tl.constexpr):
    """candidate-extraction kernel 1 (count): grid=(B,). vmT = vmin_row[b*vs] + 1e-9
        (same formula and value as the graph-tail flag's vmT; vs = the vmin_row row stride -- production vmin_row is
        a Wsort[:,0] view with stride 3); a single window (NPB_S >= kmax / NPB_P >= npair, powers of 2)
        scans the SW/PV rows, counting hits <= vmT. Out-of-range slots load other=+INF and never hit; the SW tail slots
        t>=k_np[b] are always +INF (the kernel writes every slot) and PV invalid pairs are always +INF -> the hit set is bitwise-equal to the host's
        flatnonzero(SWc<=vmc)/np.nonzero(mS). Integer counting, deterministic."""
    b = tl.program_id(0)
    vm = tl.load(vm_ptr + b.to(tl.int64) * vs) + 1e-9
    os_ = tl.arange(0, NPB_S)
    ms = os_ < kmax
    sw = tl.load(sw_ptr + b.to(tl.int64) * kmax + os_, mask=ms,
                 other=float("inf"))
    tl.store(ntt_ptr + b, tl.sum((sw <= vm).to(tl.int32), 0))
    op = tl.arange(0, NPB_P)
    mp = op < npair
    pv = tl.load(pv_ptr + b.to(tl.int64) * npair + op, mask=mp,
                 other=float("inf"))
    tl.store(npp_ptr + b, tl.sum((pv <= vm).to(tl.int32), 0))

@triton.jit
def _cand_dev_offs_kernel(ntt_ptr, npp_ptr, tto_ptr, ppo_ptr, B,
                          OB: tl.constexpr):
    """candidate-extraction kernel 2 (row offsets): grid=(1,) a single CTA (B <= 256, one window with OB a power of 2 >= B).
        tt_off/pp_off[b] = the exclusive prefix of the all-row counts (tl.cumsum single window,
        deterministic, no atomics) -> kernel 3 scatters at these offsets; the global order = row-major (rows ascending,
        in-row positions ascending) = the np.nonzero(mask) order. In stream order kernel 1 -> kernel 2 -> kernel 3 run serially (three
        in-graph launches), so the count -> offsets -> scatter dependency holds."""
    offs = tl.arange(0, OB)
    m = offs < B
    nt = tl.load(ntt_ptr + offs, mask=m, other=0)
    npp = tl.load(npp_ptr + offs, mask=m, other=0)
    tl.store(tto_ptr + offs, tl.cumsum(nt, 0) - nt, mask=m)
    tl.store(ppo_ptr + offs, tl.cumsum(npp, 0) - npp, mask=m)

@triton.jit
def _cand_dev_extract_kernel(sw_ptr, pv_ptr, vm_ptr, npc_ptr, fo_ptr,
                             iu_ptr, ju_ptr, tto_ptr, ppo_ptr,
                             ttpos_ptr, ttval_ptr, cidxs_ptr,
                             pppos_ptr, ppval_ptr, cidxp_ptr,
                             kmax, npair, OW, n, cap, vs, fs,
                             NPB_S: tl.constexpr, NPB_P: tl.constexpr):
    """candidate-extraction kernel 3 (compacting scatter): grid=(B,). Each row is re-scanned in a single window; the in-row exclusive
        prefix (tl.cumsum) + the row base offset (kernel 2) give positions -> a deterministic scatter (each hit's output position
        unique -> atomics forbidden): the SW segment -> tt_pos (π-order slots) / tt_val (SW values, bit-faithful) /
        cidx_sf = np_cols[b,t] (read in-kernel, .to(int32) widening on the int16 arm); the PV segment
        -> pp_pos/pp_val/cidx_pp with the columns pair-adjacent (fo[b,iu[p]], fo[b,ju[p]]; fo is
        a np_cols[:, :OW] row view -> read directly with row stride fs). cap = the bucket capacity: hits with dst >= cap are
        mask-dropped as pathological (the host falls back to the live full path on kernel 1's counts; correctness unchanged);
        below the limit the scatter set matches the counts (kernels 1/2/3 share window and threshold -> the same hit set)."""
    b = tl.program_id(0).to(tl.int64)
    vm = tl.load(vm_ptr + b * vs) + 1e-9
    # ---- SW single-flip segment ----
    os_ = tl.arange(0, NPB_S)
    ms = os_ < kmax
    sw = tl.load(sw_ptr + b * kmax + os_, mask=ms, other=float("inf"))
    hit = sw <= vm
    ci = hit.to(tl.int32)
    dst = tl.load(tto_ptr + b) + tl.cumsum(ci, 0) - ci
    keep = hit & (dst < cap)
    col = tl.load(npc_ptr + b * n + os_, mask=ms, other=0)
    tl.store(ttpos_ptr + dst, os_.to(tl.int32), mask=keep)
    tl.store(ttval_ptr + dst, sw, mask=keep)
    tl.store(cidxs_ptr + dst, col.to(tl.int32), mask=keep)
    # ---- PV pair segment (columns pair-adjacent = the Run row order) ----
    op = tl.arange(0, NPB_P)
    mp = op < npair
    pv = tl.load(pv_ptr + b * npair + op, mask=mp, other=float("inf"))
    hitp = pv <= vm
    cp = hitp.to(tl.int32)
    dstp = tl.load(ppo_ptr + b) + tl.cumsum(cp, 0) - cp
    keepp = hitp & (dstp < cap)
    ip = tl.load(iu_ptr + op, mask=mp, other=0)
    jp = tl.load(ju_ptr + op, mask=mp, other=0)
    ci_ = tl.load(fo_ptr + b * fs + ip, mask=mp & keepp, other=0)
    cj_ = tl.load(fo_ptr + b * fs + jp, mask=mp & keepp, other=0)
    tl.store(pppos_ptr + dstp, op.to(tl.int32), mask=keepp)
    tl.store(ppval_ptr + dstp, pv, mask=keepp)
    tl.store(cidxp_ptr + 2 * dstp, ci_.to(tl.int32), mask=keepp)
    tl.store(cidxp_ptr + 2 * dstp + 1, cj_.to(tl.int32), mask=keepp)

@triton.jit
def _minfirst_kernel(SW_ptr, PV_ptr, W0_ptr, swmin_ptr, swfirst_ptr,
                     pvmin_ptr, pvfirst_ptr, vmin_ptr, margin_ptr,
                     nnear_ptr, flag_ptr, n, npair, ssw, spv,
                     TIE: tl.constexpr, BLK: tl.constexpr):
    """Winner-chain fused kernel, grid=(B,). A single-pass sequential (min, first_idx) scan ≡
        the min->==->where->amin chain (the 1<<30 sentinel has the same semantics); margin/vmin = a pure min/max network over the
        three values w_osd0/sw/pv (zero add/sub -> ≡ taking sort(Wa)[:,0] and [:,1]-[:,0]
        bitwise); with TIE, a second scan with vmT=vmin+1e-9 counts n_near (integer-exact).
        no atomics, a single writer -> bitwise-deterministic."""
    b = tl.program_id(0)
    big = 1 << 30
    mn = tl.full((), float("inf"), tl.float64)
    fi = tl.full((), big, tl.int64)
    for t0 in range(0, n, BLK):
        idx = t0 + tl.arange(0, BLK)
        v = tl.load(SW_ptr + b * ssw + idx, mask=idx < n,
                    other=float("inf"))
        bm = tl.min(v, axis=0)
        bfi = tl.min(tl.where(v == bm, idx.to(tl.int64), big), axis=0)
        take = (bm < mn) | ((bm == mn) & (bfi < fi))
        mn = tl.where(take, bm, mn)
        fi = tl.where(take, bfi, fi)
    tl.store(swmin_ptr + b, mn)
    tl.store(swfirst_ptr + b, fi)
    mp = tl.full((), float("inf"), tl.float64)
    fp = tl.full((), big, tl.int64)
    for p0 in range(0, npair, BLK):
        idx = p0 + tl.arange(0, BLK)
        v = tl.load(PV_ptr + b * spv + idx, mask=idx < npair,
                    other=float("inf"))
        bm = tl.min(v, axis=0)
        bfi = tl.min(tl.where(v == bm, idx.to(tl.int64), big), axis=0)
        take = (bm < mp) | ((bm == mp) & (bfi < fp))
        mp = tl.where(take, bm, mp)
        fp = tl.where(take, bfi, fp)
    tl.store(pvmin_ptr + b, mp)
    tl.store(pvfirst_ptr + b, fp)
    a = tl.load(W0_ptr + b)
    x = tl.minimum(a, mn)
    y = tl.maximum(a, mn)
    lo = tl.minimum(x, mp)
    mid = tl.minimum(y, tl.maximum(x, mp))
    tl.store(vmin_ptr + b, lo)
    tl.store(margin_ptr + b, mid - lo)
    if TIE:
        vmT = lo + 1e-9
        cnt = tl.zeros((), dtype=tl.int32)
        for t0 in range(0, n, BLK):
            idx = t0 + tl.arange(0, BLK)
            v = tl.load(SW_ptr + b * ssw + idx, mask=idx < n,
                        other=float("inf"))
            cnt += tl.sum((v <= vmT).to(tl.int32), axis=0)
        for p0 in range(0, npair, BLK):
            idx = p0 + tl.arange(0, BLK)
            v = tl.load(PV_ptr + b * spv + idx, mask=idx < npair,
                        other=float("inf"))
            cnt += tl.sum((v <= vmT).to(tl.int32), axis=0)
        nn = (1 + cnt).to(tl.int64)
        tl.store(nnear_ptr + b, nn)
        tl.store(flag_ptr + b, (nn > 1).to(tl.int8))


def log(msg: str) -> None:
    print(f"[osd_gpu] {msg}", flush=True)


def matrix_key(M) -> str:
    """Matrix content hash (the sector_bpgpu.matrix_key recipe; independent of the H shot -> reusable across batches)."""
    Mc = sp.csr_matrix(M)
    h = hashlib.sha1()
    h.update(str(Mc.shape).encode())
    h.update(np.ascontiguousarray(Mc.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(Mc.indices, dtype=np.int64).tobytes())
    return h.hexdigest()


def _unpack_bool_rows(words: torch.Tensor, m: int) -> torch.Tensor:
    """Inverse of _pack_bool_rows: a word row pack (B, rw) -> (B, m) bool."""
    B, rw = words.shape
    sh = torch.arange(64, device=words.device, dtype=torch.int64)
    bits = ((words.unsqueeze(2) >> sh[None, None, :]) & 1) != 0
    return bits.reshape(B, rw * 64)[:, :m]


# ------------------------------------------------------------------ #
# single shape (distinct matrix): offline tables + bit packing + canonical scheduling + batch OSD-CS   #
# ------------------------------------------------------------------ #
class _OsdShape:
    def __init__(self, M, priors, *, order, device):
        Md = sp.csr_matrix(M)
        self.M = Md
        self.m, self.n = Md.shape
        self.key = matrix_key(Md)
        self.order = int(min(order, self.n))
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.dev = dev
        Hb = np.ascontiguousarray(Md.toarray() != 0, dtype=bool)
        M0 = pack_rows(Hb)                                   # (R, wc+1): last word = companion bits
        self.pack_roundtrip = bool(np.array_equal(unpack_words(M0, self.n), Hb))
        if not self.pack_roundtrip:
            raise AssertionError("pack_rows roundtrip failed")
        self.M0 = M0
        self.wc, self.W = M0.shape[1] - 1, M0.shape[1]
        # the v10f GE kernel window is W<=159 (no out-of-window fallback; production shapes W=89/90)
        assert self.W <= 159, f"OSD word width W={self.W} outside the v10f window (<=159)"
        self.M0_t = torch.from_numpy(M0).to(dev)
        # weight classes: unique prior values (13 classes on real data; weight = sum_v cnt_v*log(1/p_v), exact integer counting)
        priors = np.asarray(priors, dtype=np.float64)
        assert priors.shape[0] == self.n
        self.priors = priors
        self.w_uniq = np.unique(priors)
        if self.w_uniq.size > 128:
            raise ValueError(f"{self.w_uniq.size} unique prior values > 128 (13 on real data);"
                             "class decomposition table too large; discretize the priors")
        self.cls_col = np.searchsorted(self.w_uniq, priors).astype(np.int64)
        self.n_cls = int(self.w_uniq.size)
        self.w_log = np.log(1.0 / self.w_uniq)               # (C,) f64 class weights
        self.w_full_np = np.log(1.0 / priors)                # (n,) f64 per-column weights
        self.w_log_t = torch.from_numpy(self.w_log).to(dev)
        self.cls_col_t = torch.from_numpy(self.cls_col).to(dev)
        self.rw = (self.m + 63) // 64
        self._rows = torch.arange(self.m, device=dev)


    # ---------------- input normalization ---------------- #
    def _to_syn_tensor(self, syn) -> torch.Tensor:
        if not torch.is_tensor(syn):
            syn = torch.from_numpy(np.ascontiguousarray(syn))
        if syn.dtype != torch.uint8:
            syn = syn.to(torch.uint8)
        if syn.device != self.dev:
            syn = syn.to(self.dev)
        if syn.dim() != 2 or syn.shape[1] != self.m:
            raise ValueError(f"syn expected as (B,{self.m}) u8, got {tuple(syn.shape)}")
        return syn

    def _to_llr_tensor(self, llr) -> torch.Tensor:
        if not torch.is_tensor(llr):
            llr = torch.from_numpy(np.ascontiguousarray(llr, dtype=np.float64))
        llr = llr.to(self.dev, torch.float64)
        if llr.dim() != 2 or llr.shape[1] != self.n:
            raise ValueError(f"llr expected as (B,{self.n}) f64, got {tuple(llr.shape)}")
        return llr


    # ---------------- main entry: batch OSD-CS ---------------- #
    @torch.no_grad()
    def decode(self, llr, syn, chunk_rows: int = 256) -> dict:
        llr = self._to_llr_tensor(llr)
        syn = self._to_syn_tensor(syn)
        B = llr.shape[0]
        # the chunk row count is always the graph's fixed size _GRAPH_BMAX (=256, the production chunk_rows);
        # when (cr==bmax, m<=512, W<=160) fails, the call raises; production shapes always satisfy it.
        bm = _active_bmax()
        cr = max(1, int(chunk_rows))
        if cr > bm:
            cr = bm
        if chunk_rows == 256 and cr < bm:
            cr = bm
        if not (self.dev.type == "cuda" and cr == bm and self.m <= 512
                and self.W <= 160):
            raise RuntimeError(
                f"OSD graph path preconditions unmet (dev={self.dev.type}, chunk={cr}/{bm}, "
                f"m={self.m}, W={self.W}); there is no eager fallback")
        outs = []
        for c0 in range(0, B, cr):
            lc = llr[c0:c0 + cr].contiguous()
            sc = syn[c0:c0 + cr].contiguous()
            outs.append(self._decode_chunk_graph(lc, sc))
        if len(outs) == 1:
            # single-chunk groups (most of the production 84 chunks are 1 chunk/group) return directly
            # -- the chunk output is privately owned (the graph clones it),
            # cat on a single tensor = a redundant full copy (x7); skipping changes neither values nor ownership semantics.
            return outs[0]
        dt = {"decoding": torch.bool, "feasible": torch.bool,
              "best_kind": torch.int64, "rank": torch.int64, "k_np": torch.int64,
              "weight": torch.float64, "margin": torch.float64}
        return {k: (torch.cat([o[k] for o in outs], 0) if outs
                    else torch.empty(0, device=self.dev, dtype=v))
                for k, v in dt.items()}


    # ---------------- whole-chunk CUDA graph (the only chunk path) ---------------- #
    def _decode_chunk_graph(self, llr, syn) -> dict:
        """Chunk entry of the graph path: fill the static input buffers -> one graph replay -> host-side
        tie refinement / tie-row reconstruction (data-dependent branches are uncapturable, moved out of the graph) -> clone the outputs (static buffers
        are overwritten by the next chunk's replay). One graph per geometry key (m,W,rw,n,C,order) x capacity bmax
        (bmax = the P pool capacity, < 256 under the item-7 adaptation); remainder chunks reuse the same graph with zero-padded rows (row-independent
        operators; the padded rows' output slices are discarded)."""
        B = llr.shape[0]
        geo = (self.m, self.W, self.rw, self.n, self.n_cls, self.order)
        bmax = _active_bmax()
        # The graph key includes the GE form/threads/CHK/capacity: changing kernel or capacity must recapture (a geometry-only key
        # would let a _GE_NATIVE swap replay a graph captured with the other kernel; buffer pools are shared by (geometry, capacity),
        # pointers unchanged). The tscan/wpi variants key independently; so does the near-tie flag at the capture body's tail.
        # The graph-body differences (argsort elimination / the Mv*wsum fusion) are keyed too: the npsc/mvf segments
        # (a flag flip -> a new key recaptures, so a graph captured under the other setting is never reused; the off-state segments npas/mvc are distinguished the same way).
        # Same rule: tb2/tb1 (the T_build kernel form) + np16/np64
        # (the np_cols element width) are keyed. The res segment is keyed (the residency
        # wave grid pinned to 0). The key shape keeps the zero-env values verbatim.
        gkey = (geo, bmax, (("res")),
                (_GE_THREADS, _GE_NATIVE_CHK),
                ((("res10f")), _GE_THREADS,
                 0),
                "gpost1",
                "npsc",
                "mvf",
                "tb2v2",
                "np64",
                "cndp" if _CAND_POPC_KERNEL is not None else "cnds",
                "minf")
        P = _GRAPH_POOLS.get((geo, bmax))
        if P is None:
            P = _new_graph_pool(geo, self.dev, bmax)
            _GRAPH_POOLS[(geo, bmax)] = P
        rec = _GRAPH_RECS.get(gkey)
        if rec is None:
            rec = self._capture_chunk_graph(P)
            _GRAPH_RECS[gkey] = rec
        if P["cur_shape"] != self.key:                  # per-shape constants (fixed pointers, refreshed contents)
            P["M0"].copy_(self.M0_t)
            P["cls"].copy_(self.cls_col_t)
            P["wlog"].copy_(self.w_log_t)
            P["cur_shape"] = self.key
        P["llr"][:B].copy_(llr)
        P["syn"][:B].copy_(syn)
        rec["graph"].replay()
        return self._graph_post(rec, B)

    @capture_locked                      # exclusive capture window for the osd slot graph
    def _capture_chunk_graph(self, P):
        """Side-stream warm-up (JIT/allocator ready, the official recipe) -> capture the whole
        _decode_chunk_graph_body chain. Captured allocations go to the graph-private pool; the returned state reference serves post-replay host reads.
        Capacity = the pool capacity P["bmax"] (< 256 under the item-7 adaptation zero-pads remainder chunks to it, reusing the same graph)."""
        B = P["bmax"]
        P["M0"].copy_(self.M0_t)
        P["cls"].copy_(self.cls_col_t)
        P["wlog"].copy_(self.w_log_t)
        P["cur_shape"] = self.key
        device_sync()   # capture-window safe device sync
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):                          # side-stream warm-up x2
                self._decode_chunk_graph_body(P, B)
        torch.cuda.current_stream().wait_stream(s)
        device_sync()   # capture-window safe device sync
        t0 = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        # capture error mode THREAD_LOCAL. torch.cuda.graph defaults to capture_error_mode='global'; while the window is open,
        # other threads' unsafe APIs (device/stream/event syncs, non-graph-private-pool allocations, etc.) are rejected process-wide
        # (cudaErrorStreamCaptureUnsupported, message "operation not permitted when stream
        # is capturing"); the stranded error surfaces at the main thread's next torch checkpoint (device_sync), failing that
        # wave. Under THREAD_LOCAL other threads' calls are legal (cuda_graph.py items c/d); dual-window mutual exclusion still rests on
        # _CAPTURE_LOCK (cuda_graph.py item a). The capture body and the replay values change nothing; only the error policy changes.
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            state = self._decode_chunk_graph_body(P, B)
        device_sync()   # capture-window safe device sync
        log(f"chunk graph captured: geo={P['geo']}, "
            f"{(time.perf_counter() - t0) * 1e3:.0f} ms")
        # near-tie flag finalize assets (read once after capture, cached in rec): the tie flag's pinned readback buffer
        # (256B, for a single async D2H) + host numpy of iu/ju -- triu_indices(OW) is
        # a geometry constant, so no per-chunk .cpu() sync is needed for it. Do not read the capture-time
        # state["iu"]/["ju"]: stream capture only records kernels without executing, so a .cpu() after capture and before the first replay reads
        # unwritten graph-private pool memory (e.g. all zeros -> iuc/juc all 0 -> wrong tie-refinement rows);
        # instead compute the same thing directly on CPU (the integer pair enumeration is value-identical to the CUDA version).
        OW = min(self.order, self.n)
        iu_h = torch.triu_indices(OW, OW, offset=1)
        return {"graph": g, "state": state, "geo": P["geo"], "bmax": P["bmax"],
                "flag_pin": torch.empty(P["bmax"], dtype=torch.bool,
                                        pin_memory=True),
                "iu_np": iu_h[0].contiguous().numpy(),
                "ju_np": iu_h[1].contiguous().numpy()}

    @capture_locked                      # exclusive capture window for the osd slot graph (async)
    def _capture_chunk_graph_async(self, P, slot):
        """Async pipeline double-buffered graph capture: the body keeps the sync graph path's arithmetic order; the only differences are two pure copies at the graph tail
        -- 1) the near-tie flag (tie_tail=True always on, the in-graph flag part) and 2) the 7 outputs copied into this slot's private staging P["async_stage"][slot] (a
        fixed pool pointer, preallocated before the first capture). The side-stream warm-up x2 matches _capture_chunk_graph
        (warm-up and capture take the same arguments -- allocator/operator parity). Capacity = P["bmax"]
        (always _GRAPH_BMAX); the slot count = _ASYNC_SLOTS."""
        B = P["bmax"]
        P["M0"].copy_(self.M0_t)
        P["cls"].copy_(self.cls_col_t)
        P["wlog"].copy_(self.w_log_t)
        P["cur_shape"] = self.key
        stage = P.setdefault("async_stage", {}).get(slot)
        if stage is None:
            dev = self.dev
            stage = {
                "dec": torch.empty(B, self.n, dtype=torch.bool, device=dev),
                "feasible": torch.empty(B, dtype=torch.bool, device=dev),
                "best_w": torch.empty(B, dtype=torch.float64, device=dev),
                "best_kind": torch.empty(B, dtype=torch.int64, device=dev),
                "rank": torch.empty(B, dtype=torch.int64, device=dev),
                "k_np": torch.empty(B, dtype=torch.int64, device=dev),
                "margin": torch.empty(B, dtype=torch.float64, device=dev),
            }
            P["async_stage"][slot] = stage
        device_sync()   # capture-window safe device sync
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):                          # side-stream warm-up x2
                self._decode_chunk_graph_body(P, B, tie_tail=True, stage=stage)
        torch.cuda.current_stream().wait_stream(s)
        device_sync()   # capture-window safe device sync
        t0 = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        # same as above: capture error mode THREAD_LOCAL
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            state = self._decode_chunk_graph_body(P, B, tie_tail=True, stage=stage)
        device_sync()   # capture-window safe device sync
        log(f"chunk graph captured (async slot{slot}): geo={P['geo']}, "
            f"{(time.perf_counter() - t0) * 1e3:.0f} ms")
        OW = min(self.order, self.n)
        iu_h = torch.triu_indices(OW, OW, offset=1)
        return {"graph": g, "state": state, "geo": P["geo"], "slot": slot,
                "bmax": P["bmax"], "stage": stage,
                "flag_pin": torch.empty(P["bmax"], dtype=torch.bool,
                                        pin_memory=True),
                "iu_np": iu_h[0].contiguous().numpy(),
                "ju_np": iu_h[1].contiguous().numpy()}

    def _decode_chunk_graph_body(self, P, B, tie_tail=False, stage=None):
        """Graph capture body (static shapes, no host syncs / data-dependent branches). Same arithmetic
        order as _decode_chunk, with only three differences (none changes output values): 1) kmax static at n -- slots t>=k_np[b]
        always write INF, leaving sw_min/sw_first/winner/margin bitwise unchanged; k_np>=order is required so
        OW=min(order,n)=order matches eager; 2) tie refinement and
        the winner values depending on it move to _graph_post (the graph computes pre-tie values first; tie rows are overwritten afterwards);
        3) the sel1/sel2 reconstruction branches become unconditional (mask semantics give the same end values as if-skip). Scalar shape
        constants (the w_log class weights) always pass in via buffer pointers (P["wlog"]), never baked as python scalars."""
        m, n, W, wc, rw = self.m, self.n, self.W, self.wc, self.rw
        dev = self.dev
        import triton                                     # noqa: F401 (required by the capture body)
        ar = torch.arange(B, device=dev)
        A, T = P["A"], P["T"]
        used, piv_col = P["used"], P["piv_col"]
        # ---- A_init / argsort / ledger zeroing (static buffers, rewritten on replay) ----
        A.copy_(P["M0"].unsqueeze(0).expand(B, -1, -1))
        A[:, :, W - 1].copy_(P["syn"])                   # u8->i64, same as the eager assignment
        pi = torch.argsort(P["llr"], dim=1, stable=True)
        used.zero_()
        piv_col.fill_(-1)
        # ---- GE: the native v10f three-cut fused kernel (the only GE path; W<=159 asserted in _OsdShape,
        # the final state is bitwise-equal to ge_elim_res) ----
        _load_ge_native().ge_elim_res_v10f(
            A, pi, used.view(torch.int8), piv_col, _GE_THREADS,
            0)
        # ---- pivot ledger / feasibility / x0 ----
        augbit = (A[:, :, W - 1] & 1) != 0
        zero_rows = ~used & (A[:, :, :wc] == 0).all(2)
        feasible = ~(zero_rows & augbit).any(1)
        x0_rows = augbit & used
        rank = used.sum(1)
        # ---- T transpose (the bit-level kernel fully overwrites the pool buffers; the repacked v2 kernel via _t_build_launch) ----
        _t_build_launch(A, T, m, W, m * W, n, rw)
        # ---- weight-class row masks Mv and the x0 row pack (_MV_FUSED fusion / the torch chain) ---- #
        wlog = P["wlog"]
        # _MV_FUSED fusion: the 13x _pack_bool_rows class-mask chain + the wsum 13-popcount chain ->
        # _mv_pack_kernel (class-parallel Mv/x0w packing + integer class counts) + _w_osd0_kernel
        # (ascending-v left fold, the eager wsum's arithmetic order -> w_osd0 bitwise-identical; decision
        # columns protected). The Mv/x0w layout matches the torch chain (B,C,rw)/(B,rw) -> the downstream
        # cand kernels and the wlog passing change nothing.
        C = self.n_cls
        Mv = torch.empty(B, C, rw, dtype=torch.int64, device=dev)
        x0w = torch.empty(B, rw, dtype=torch.int64, device=dev)
        wcnt = torch.empty(B, C, dtype=torch.int32, device=dev)
        _mv_pack_kernel[(B, C + 1)](
            used.view(torch.int8), piv_col, P["cls"], x0_rows.view(torch.int8),
            Mv, x0w, wcnt, m, rw, C)
        w_osd0 = torch.empty(B, dtype=torch.float64, device=dev)
        _w_osd0_kernel[(B,)](wcnt, wlog, w_osd0, C)
        tvals = torch.arange(n, device=dev, dtype=torch.int64)
        tvals_k = tvals.unsqueeze(0).expand(B, n)
        # ---- the non-pivot column table in π order (kmax static = n; _NP_SCATTER eliminates argsort) ---- #
        ispiv = torch.zeros(B, n + 1, dtype=torch.bool, device=dev)
        ispiv[ar.unsqueeze(1), torch.where(used, piv_col, n)] = used
        ispiv = ispiv[:, :n]
        # _NP_SCATTER np_cols = the single-CTA-per-row deterministic compaction kernel (front segment: π-order non-pivots +
        # pivot columns appended in column order at the tail, bitwise-equal to t_rank.argsort(stable)). NPB = a power of 2 >= n
        # (5590->8192). There is no inv_pi scatter
        # (on the _NP_SCATTER arm, np_cols comes straight from the compaction kernel and inv_pi has no consumer;
        # the off arm's argsort(pi) keeps the live semantics); ispiv passes
        # its row stride n+1 to read the slice directly (removing the .contiguous() full copy; the values read are bitwise-equal).
        # with _NPC_INT16 on, np_cols elements are int16 (value range 0..n-1, the gkey np16
        # segment; consumers widen explicitly, see _cand_single/_cand_pair/the reconstruction gathers).
        NPB = max(1, 1 << (max(1, n) - 1).bit_length())
        np_cols = torch.empty(B, n, dtype=_npcols_dtype(n), device=dev)
        _np_compact_kernel[(B,)](pi, ispiv.view(torch.int8),
                                 np_cols, n, int(ispiv.stride(0)),
                                 NP_BLOCK=NPB,
                                 OUT16=False,
                                 num_warps=16)
        k_np = (~ispiv).sum(1)
        kmax = n                                           # static (a capture requirement)
        # ---- single-flip scan (fused kernel; SW allocated at capture time in the graph-private pool, rewritten on replay) ----
        # no prefill (the kernel's mask=tmask (= t<kmax) writes every slot -- val slots get the computed value,
        # the rest +INF, bitwise-equal to a torch.full(INF) prefill; empty saves one full-image fill).
        INF = float("inf")
        SW = torch.empty((B, kmax), dtype=torch.float64, device=dev)
        RWB = max(1, 1 << (max(1, rw) - 1).bit_length())
        # C-micro cut 1: the hardware popc twin kernel (bitwise-equal; falls back to the SWAR kernel when libdevice is unavailable)
        _ck = _CAND_POPC_KERNEL if _CAND_POPC_KERNEL is not None \
            else _cand_single_kernel
        _ck[(B, triton.cdiv(kmax, 128))](
            T, x0w, Mv, wlog, P["cls"], np_cols, k_np, SW,
            n, rw, self.n_cls, kmax, RW_B=RWB, BLK=128, num_warps=4)
        # the two sw outputs come straight from _minfirst_kernel (that kernel launches after
        # cand_pair below, in one place); this branch only preallocates the receiving buffers. With =0 the live chain below runs (byte for byte).
        sw_min = torch.empty(B, dtype=torch.float64, device=dev)
        sw_first = torch.empty(B, dtype=torch.int64, device=dev)
        # ---- forward-order non-pivot pairwise combinations (OW=order; the gate asserts k_np>=order) ----
        OW = min(self.order, kmax)
        fo = np_cols[:, :OW]
        fo_valid = tvals_k[:, :OW] < k_np.unsqueeze(1)
        foi = torch.where(fo_valid, fo, torch.zeros_like(fo))
        iu, ju = torch.triu_indices(OW, OW, offset=1, device=dev)
        npair = int(iu.shape[0])
        PV = torch.empty(B, npair, dtype=torch.float64, device=dev)
        _cand_pair_kernel[(B, triton.cdiv(npair, 128))](
            T, x0w, Mv, wlog, P["cls"], foi,
            fo_valid.to(torch.uint8).contiguous(), iu, ju, PV,
            n, rw, self.n_cls, npair, OW, RW_B=RWB, BLK=128, num_warps=4)
        # ---- winner (osd0 -> single flip -> pair; replace only on strictly smaller) + the weight margin ----
        best_w = w_osd0.clone()
        best_kind = torch.zeros(B, dtype=torch.int64, device=dev)
        best_t = torch.zeros(B, dtype=torch.int64, device=dev)
        # the pv/wa/sort/margin chain -> one kernel produces it all at once (the two pv pieces +
        # vmin/margin + n_near/the flag); downstream cand_dev reads vmin_row (row stride 1,
        # passed as the count kernel's vs argument) and the graph tail only writes the flag.
        pv_min = torch.empty(B, dtype=torch.float64, device=dev)
        pv_first = torch.empty(B, dtype=torch.int64, device=dev)
        vmin_row = torch.empty(B, dtype=torch.float64, device=dev)
        margin = torch.empty(B, dtype=torch.float64, device=dev)
        n_near = torch.empty(B, dtype=torch.int64, device=dev)
        k2_flag = torch.empty(B, dtype=torch.int8, device=dev)
        _minfirst_kernel[(B,)](
            SW, PV, w_osd0, sw_min, sw_first, pv_min, pv_first,
            vmin_row, margin, n_near, k2_flag,
            kmax, int(PV.shape[1]), int(SW.stride(0)), int(PV.stride(0)),
            TIE=True, BLK=1024, num_warps=8)
        # The winner chain's reads of sw_min/sw_first must come after the _minfirst_kernel launch (the buffers are
        # filled by that kernel).
        upd = sw_min < best_w
        best_w = torch.where(upd, sw_min, best_w)
        best_kind = torch.where(upd, torch.ones_like(best_kind), best_kind)
        best_t = torch.where(upd, sw_first, best_t)
        upd2 = pv_min < best_w
        best_w = torch.where(upd2, pv_min, best_w)
        best_kind = torch.where(upd2, torch.full_like(best_kind, 2), best_kind)
        best_t = torch.where(upd2, pv_first, best_t)
        # ---- reconstruction (pre-tie values; tie rows are overwritten by _graph_post; sel1/sel2 made unconditional) ----
        sel1 = best_kind == 1
        sel2 = best_kind == 2
        x0p = x0_rows.clone()
        col1 = torch.zeros(B, dtype=torch.int64, device=dev)
        col2 = torch.zeros(B, dtype=torch.int64, device=dev)
        cs1 = torch.gather(np_cols, 1,
                           best_t.clamp(max=kmax - 1).unsqueeze(1)).squeeze(1)
        cs1 = torch.where(sel1, cs1, torch.zeros_like(cs1))
        cs1 = cs1.to(torch.int64)   # explicit widening for the int16 arm (zero cost on the int64 arm)
        Rp = _unpack_bool_rows(T[ar, cs1], m)
        x0p ^= Rp & used & sel1.unsqueeze(1)
        col1 = torch.where(sel1, cs1, col1)
        ti = torch.gather(iu.unsqueeze(0).expand(B, -1), 1,
                          best_t.clamp(max=PV.shape[1] - 1).unsqueeze(1)).squeeze(1)
        tj = torch.gather(ju.unsqueeze(0).expand(B, -1), 1,
                          best_t.clamp(max=PV.shape[1] - 1).unsqueeze(1)).squeeze(1)
        ci = torch.gather(fo, 1, ti.clamp(max=OW - 1).unsqueeze(1)).squeeze(1) \
            .to(torch.int64)       # explicit widening for the int16 arm (zero cost on the int64 arm)
        cj = torch.gather(fo, 1, tj.clamp(max=OW - 1).unsqueeze(1)).squeeze(1) \
            .to(torch.int64)
        Ri = _unpack_bool_rows(T[ar, ci], m)
        Rj = _unpack_bool_rows(T[ar, cj], m)
        x0p ^= (Ri ^ Rj) & used & sel2.unsqueeze(1)
        col1 = torch.where(sel2, ci, col1)
        col2 = torch.where(sel2, cj, col2)
        decw = torch.zeros(B, n + 1, dtype=torch.bool, device=dev)
        decw[ar.unsqueeze(1), torch.where(used, piv_col, n)] = x0p & used
        dec = decw[:, :n].clone()
        dec[ar, col1] |= best_kind >= 1
        dec[ar, col2] |= best_kind == 2
        if tie_tail:
            # Async capture body (tie_tail=True always on,
            # reusing the same part): near-tie detection runs inside the graph -- the same formula as the eager
            # _graph_post n_near (the in-graph SW/PV/vmin values are bitwise-equal to eager; integer-exact -> the same
            # flag set); the flag writes the static pool buffer P["tie_flag"] for a single small host D2H read.
            # tol=1e-9 is a global constant (not per-shape), safe to bake into the capture body. The zero-padded rows of remainder chunks
            # have arbitrary flag values; the host reads only [:B].
            # n_near is already computed by _minfirst_kernel with the same window and threshold (the same vmT formula;
            # L0-battery backed), so only the flag is written -- removing 4 compare/sum reduction launches.
            P["tie_flag"].copy_(n_near > 1)
        if tie_tail:
            # device-side candidate extraction (async capture body only, tie_tail always on): a graph-tail flag
            # scan of SW/PV with the same vmT formula -> row counts -> a single-CTA row-offset kernel -> a deterministic compacting scatter
            # (single-window cumsum positioning, no atomics; the _np_compact precedent). The outputs live in pool buffers
            # P["cdev"] (preallocated by _cand_dev_pool on the warm-up's first call before capture, the same laziness as P["piinv"]);
            # _async_prefetch reads the small pieces back; the full-width SW/PV D2H and the host's
            # flatnonzero loop disappear. The gkey "cdv" segment prevents reuse of a graph captured without it; the strides vs/fs are python ints at
            # capture time (vmin_row = a Wsort[:,0] view with stride 3 / fo = a np_cols[:,:OW]
            # view with stride n); tensor lifetimes stay stable across replays.
            cdv = _cand_dev_pool(P)
            NPB_S = max(1, 1 << (max(1, kmax) - 1).bit_length())
            NPB_P = max(1, 1 << (max(1, npair) - 1).bit_length())
            OB = max(1, 1 << (max(1, B) - 1).bit_length())
            _cand_dev_count_kernel[(B,)](
                SW, PV, vmin_row, cdv["n_tt"], cdv["n_pp"], kmax, npair,
                int(vmin_row.stride(0)), NPB_S=NPB_S, NPB_P=NPB_P,
                num_warps=16)
            _cand_dev_offs_kernel[(1,)](cdv["n_tt"], cdv["n_pp"],
                                        cdv["tt_off"], cdv["pp_off"], B,
                                        OB=OB)
            _cand_dev_extract_kernel[(B,)](
                SW, PV, vmin_row, np_cols, fo, iu, ju, cdv["tt_off"],
                cdv["pp_off"], cdv["tt_pos"], cdv["tt_val"], cdv["cidx_sf"],
                cdv["pp_pos"], cdv["pp_val"], cdv["cidx_pp"],
                kmax, npair, OW, n, cdv["cap"], int(vmin_row.stride(0)),
                int(fo.stride(0)), NPB_S=NPB_S, NPB_P=NPB_P, num_warps=16)
        if stage is not None:
            # Async double buffering: the graph tail copies the 7 outputs into this slot's private staging (a fixed
            # pool pointer, preallocated at capture); finalize(i) only reads/writes slot(i%2) while replay(i+1) writes
            # the other slot -> no overwrite race between the host finalize and the next chunk's replay. Pure copies, no value change.
            for k, src in (("dec", dec), ("feasible", feasible),
                           ("best_w", best_w), ("best_kind", best_kind),
                           ("rank", rank), ("k_np", k_np), ("margin", margin)):
                stage[k].copy_(src, non_blocking=True)
        # tie_flag = a reference to the static pool buffer (the near-tie flag is written into P["tie_flag"] at the graph-body tail, not a
        # graph-private pool allocation; carried out via state for _graph_post to read)
        return {"dec": dec, "feasible": feasible, "best_w": best_w,
                "best_kind": best_kind, "best_t": best_t, "margin": margin,
                "rank": rank, "k_np": k_np, "SW": SW, "PV": PV,
                "vmin_row": vmin_row, "np_cols": np_cols, "fo": fo,
                "iu": iu, "ju": ju, "used": used, "piv_col": piv_col,
                "x0_rows": x0_rows, "T": T, "tie_flag": P["tie_flag"]}

    def _graph_post(self, rec, B) -> dict:
        """Post-replay host finalize: near-tie detection -> vendor accumulation-order refinement and re-judging of tie rows
        (numpy, the _TIE_BATCH formula) -> tie-row reconstruction overwrite (row-independent operators) -> cloned outputs
        (static/private-pool buffers get overwritten by the next chunk).

        The refinement body itself is _tie_refine_core."""
        st = rec["state"]
        dev = self.dev
        tol = 1e-9
        SW, PV, vmin = st["SW"][:B], st["PV"][:B], st["vmin_row"][:B]
        n_near = torch.ones(B, dtype=torch.int64, device=dev)
        n_near += (SW <= (vmin + tol).unsqueeze(1)).sum(1)
        n_near += (PV <= (vmin + tol).unsqueeze(1)).sum(1)
        tie_rows = torch.nonzero(n_near > 1, as_tuple=False).flatten().tolist()
        if tie_rows:
            tr = torch.as_tensor(tie_rows, dtype=torch.long, device=dev)
            nd = {
                "SWc": st["SW"][tr].cpu().numpy(),
                "PVc": st["PV"][tr].cpu().numpy(),
                "vmc": (st["vmin_row"][tr] + 1e-9).cpu().numpy(),
                "npcc": st["np_cols"][tr].cpu().numpy(),
                "foc": st["fo"][tr].cpu().numpy(),
                "usdc": st["used"][tr].cpu().numpy(),
                "pivc": st["piv_col"][tr].cpu().numpy(),
                "x0rc": st["x0_rows"][tr].cpu().numpy(),
                "iuc": st["iu"].cpu().numpy(),
                "juc": st["ju"].cpu().numpy(),
            }
            self._tie_refine_core(st, tr, tie_rows, nd)
            self._reconstruct_rows(st, tr)
        return {"decoding": st["dec"][:B].clone(),
                "feasible": st["feasible"][:B].clone(),
                "weight": st["best_w"][:B].clone(),
                "best_kind": st["best_kind"][:B].clone(),
                "rank": st["rank"][:B].to(torch.int64).clone(),
                "k_np": st["k_np"][:B].to(torch.int64).clone(),
                "margin": st["margin"][:B].clone()}


    def _tie_refine_core(self, st, tr, tie_rows, nd) -> None:
        """Near-tie rows: vendor accumulation-order refinement, re-judging + overwrite (the _graph_post inline body extracted;
        numpy inputs are prepared by the caller -- per-tensor .cpu() or the batched pinned single
        sync; both routes give the same values in the same order): candidate order [osd0] + single flips in π order + pairs i-outer j-inner,
        np.cumsum column-order left-fold refinement, the first <= min wins, margin per the _TIE_BATCH convention."""
        dev = self.dev
        n, m = self.n, self.m
        w_full = self.w_full_np
        SWc, PVc, vmc = nd["SWc"], nd["PVc"], nd["vmc"]
        npcc, foc = nd["npcc"], nd["foc"]
        usdc, pivc, x0rc = nd["usdc"], nd["pivc"], nd["x0rc"]
        iuc, juc = nd["iuc"], nd["juc"]
        n_tie = int(SWc.shape[0])
        per, r_idx, c_idx = [], [], []
        for i in range(n_tie):                        # the same convention as _TIE_BATCH
            tt = np.flatnonzero(SWc[i] <= vmc[i]).tolist()
            pp = np.flatnonzero(PVc[i] <= vmc[i]).tolist()
            per.append((tt, pp))
            for t2 in tt:
                r_idx.append(i); c_idx.append(int(npcc[i][t2]))
            for p2 in pp:
                r_idx.append(i); c_idx.append(int(foc[i][int(iuc[p2])]))
                r_idx.append(i); c_idx.append(int(foc[i][int(juc[p2])]))
        r_idx = np.asarray(r_idx, dtype=np.int64)
        c_idx = np.asarray(c_idx, dtype=np.int64)
        if c_idx.size:
            Twc = st["T"][tr[torch.as_tensor(r_idx, device=dev)],
                          torch.as_tensor(c_idx, dtype=torch.long,
                                          device=dev)].cpu().numpy()
            Run = ((Twc[:, :, None] >> np.arange(64)[None, None, :]) & 1
                   ).astype(bool).reshape(len(c_idx), -1)[:, :m]
        else:
            Run = np.zeros((0, m), dtype=bool)
        kinds, tids, bws, mgs, off = [], [], [], [], 0
        for i, (tt, pp) in enumerate(per):
            pr = usdc[i]
            pc = pivc[i][pr]
            xb = x0rc[i][pr]
            x0_np = np.zeros(n, dtype=bool)
            x0_np[pc] = xb
            Rb = Run[off: off + len(tt) + 2 * len(pp)]
            off += len(tt) + 2 * len(pp)
            Px = np.repeat(x0_np[None], 1 + len(tt) + len(pp), axis=0)
            if tt:
                qs = npcc[i][tt]                      # np.int64 column indices
                Px[1:1 + len(tt)][:, pc] = xb[None] ^ Rb[:len(tt)][:, pr]
                Px[np.arange(1, 1 + len(tt)), qs] = True
            if pp:
                Rpr = Rb[len(tt):].reshape(len(pp), 2, m)
                Pp = Px[1 + len(tt):]
                Pp[:, pc] = xb[None] ^ (Rpr[:, 0, pr] ^ Rpr[:, 1, pr])
                Pp[np.arange(len(pp)), foc[i][iuc[pp]]] = True
                Pp[np.arange(len(pp)), foc[i][juc[pp]]] = True
            exact = np.cumsum(np.where(Px, w_full[None, :], 0.0),
                              axis=1)[:, -1]
            bw = exact.min()
            win = int(np.argmin(exact))
            kinds.append(0 if win == 0 else (1 if win <= len(tt) else 2))
            tids.append(0 if win == 0 else
                        (tt[win - 1] if win <= len(tt)
                         else pp[win - 1 - len(tt)]))
            bws.append(float(bw))
            above = np.sort(exact[exact > bw])
            mgs.append(float(above[0] - bw) if above.size else 0.0)
        tr_l = torch.as_tensor(tie_rows, dtype=torch.long)
        st["best_kind"][tr_l] = torch.as_tensor(kinds, dtype=torch.int64).to(dev)
        st["best_t"][tr_l] = torch.as_tensor(tids, dtype=torch.int64).to(dev)
        st["best_w"][tr_l] = torch.as_tensor(bws, dtype=torch.float64).to(dev)
        st["margin"][tr_l] = torch.as_tensor(mgs, dtype=torch.float64).to(dev)

    def _reconstruct_rows(self, st, tr) -> None:
        """Tie-row reconstruction overwrite: a row-subset version of the _decode_chunk reconstruction operators (all row-independent,
        so the subset computation is bitwise-equal to the full batch's corresponding rows)."""
        dev = self.dev
        n, m = self.n, self.m
        kmax = n                                           # consistent with the graph body (static)
        OW = min(self.order, n)
        np_cols, fo = st["np_cols"], st["fo"]
        iu, ju, T = st["iu"], st["ju"], st["T"]
        used, piv_col, x0_rows = st["used"], st["piv_col"], st["x0_rows"]
        best_kind, best_t = st["best_kind"], st["best_t"]
        Tn = int(tr.numel())
        ar = torch.arange(Tn, device=dev)
        sel1 = best_kind[tr] == 1
        sel2 = best_kind[tr] == 2
        x0p = x0_rows[tr].clone()
        col1 = torch.zeros(Tn, dtype=torch.int64, device=dev)
        col2 = torch.zeros(Tn, dtype=torch.int64, device=dev)
        cs1 = torch.gather(np_cols[tr], 1,
                           best_t[tr].clamp(max=kmax - 1).unsqueeze(1)).squeeze(1)
        cs1 = torch.where(sel1, cs1, torch.zeros_like(cs1))
        cs1 = cs1.to(torch.int64)   # explicit widening for the int16 arm (zero cost on the int64 arm)
        Rp = _unpack_bool_rows(T[tr, cs1], m)
        x0p ^= Rp & used[tr] & sel1.unsqueeze(1)
        col1 = torch.where(sel1, cs1, col1)
        ti = torch.gather(iu.unsqueeze(0).expand(Tn, -1), 1,
                          best_t[tr].clamp(max=st["PV"].shape[1] - 1)
                          .unsqueeze(1)).squeeze(1)
        tj = torch.gather(ju.unsqueeze(0).expand(Tn, -1), 1,
                          best_t[tr].clamp(max=st["PV"].shape[1] - 1)
                          .unsqueeze(1)).squeeze(1)
        ci = torch.gather(fo[tr], 1, ti.clamp(max=OW - 1).unsqueeze(1)).squeeze(1) \
            .to(torch.int64)       # explicit widening for the int16 arm (zero cost on the int64 arm)
        cj = torch.gather(fo[tr], 1, tj.clamp(max=OW - 1).unsqueeze(1)).squeeze(1) \
            .to(torch.int64)
        Ri = _unpack_bool_rows(T[tr, ci], m)
        Rj = _unpack_bool_rows(T[tr, cj], m)
        x0p ^= (Ri ^ Rj) & used[tr] & sel2.unsqueeze(1)
        col1 = torch.where(sel2, ci, col1)
        col2 = torch.where(sel2, cj, col2)
        decw = torch.zeros(Tn, n + 1, dtype=torch.bool, device=dev)
        decw[ar.unsqueeze(1), torch.where(used[tr], piv_col[tr], n)] = \
            x0p & used[tr]
        dcr = decw[:, :n]
        dcr[ar, col1] |= best_kind[tr] >= 1
        dcr[ar, col2] |= best_kind[tr] == 2
        st["dec"][tr] = dcr


# --------------------------------------------------------------------------- #
# The async pipeline's pure-host finalize (unit-testable without CUDA): the weight segment = _tie_refine_core
# row by row with the same formula (np.cumsum column-order left fold / vendor accumulation order, first <= min wins, margin per the same convention);
# the reconstruction segment = a numpy mirror of _reconstruct_rows -- all row-independent operators; from the pinned readback
# T row-bit pack (Run, unpacked the same way as _tie_refine_core's Twc: word-major, in-word LSB-first,
# matching _unpack_bool_rows' bit layout), the result is bitwise-equal to the GPU version (no GPU operators launched anymore:
# in the async pipeline T is already overwritten by replay(i), so the data must leave the pool in the step-1 gather window).
# --------------------------------------------------------------------------- #
def _tie_refine_host(per, Run, SWc, PVc, vmc, npcc, foc, usdc, pivc, x0rc,
                     iuc, juc, w_full, n, m, dec_rows=None):
    """Returns (kinds, bws, mgs, dec_rows): kinds/bws/mgs have the same values in the same order as _tie_refine_core
    (python int/float -> as_tensor keeps f64 bit-faithful); dec_rows (t,n) bool =
    a _reconstruct_rows row-subset mirror (including kind=0 rows: the osd0 bit pattern). Inputs are all host
    numpy (SWc/PVc/.../Run already row-sliced; vmc already includes +1e-9)."""
    t = int(SWc.shape[0])
    kinds, bws, mgs = [], [], []
    if dec_rows is None:
        dec_rows = np.zeros((t, n), dtype=bool)
    off = 0
    for i, (tt, pp) in enumerate(per):
        pr = usdc[i]
        pc = pivc[i][pr]
        xb = x0rc[i][pr]
        x0_np = np.zeros(n, dtype=bool)
        x0_np[pc] = xb
        Rb = Run[off: off + len(tt) + 2 * len(pp)]
        off += len(tt) + 2 * len(pp)
        Px = np.repeat(x0_np[None], 1 + len(tt) + len(pp), axis=0)
        if tt:
            qs = npcc[i][tt]                              # np.int64 column indices
            Px[1:1 + len(tt)][:, pc] = xb[None] ^ Rb[:len(tt)][:, pr]
            Px[np.arange(1, 1 + len(tt)), qs] = True
        if pp:
            Rpr = Rb[len(tt):].reshape(len(pp), 2, m)
            Pp = Px[1 + len(tt):]
            Pp[:, pc] = xb[None] ^ (Rpr[:, 0, pr] ^ Rpr[:, 1, pr])
            Pp[np.arange(len(pp)), foc[i][iuc[pp]]] = True
            Pp[np.arange(len(pp)), foc[i][juc[pp]]] = True
        exact = np.cumsum(np.where(Px, w_full[None, :], 0.0), axis=1)[:, -1]
        bw = exact.min()
        win = int(np.argmin(exact))
        kind = 0 if win == 0 else (1 if win <= len(tt) else 2)
        kinds.append(kind)
        bws.append(float(bw))
        above = np.sort(exact[exact > bw])
        mgs.append(float(above[0] - bw) if above.size else 0.0)
        # -- pure-host reconstruction (a _reconstruct_rows row-subset mirror; row-independent operators -> bitwise-equal) --
        x0p = x0rc[i].copy()
        col1 = col2 = 0
        if kind == 1:
            Rp = Rb[win - 1]                              # the winning single-flip candidate's T bit row
            x0p ^= Rp & pr
            col1 = int(npcc[i][tt[win - 1]])
        elif kind == 2:
            k2 = win - 1 - len(tt)                        # the winning pair candidate pp[k2]
            Ri = Rb[len(tt) + 2 * k2]
            Rj = Rb[len(tt) + 2 * k2 + 1]
            x0p ^= (Ri ^ Rj) & pr
            col1 = int(foc[i][int(iuc[pp[k2]])])
            col2 = int(foc[i][int(juc[pp[k2]])])
        dec = dec_rows[i]
        dec[pc] = x0p[pr]                                 # decw scatter (pivot columns)
        if kind >= 1:
            dec[col1] = True                              # dec[ar,col1] |= kind>=1
        if kind == 2:
            dec[col2] = True                              # dec[ar,col2] |= kind==2
    return kinds, bws, mgs, dec_rows


def _per_from_ci(ci) -> list:
    """_CAND_VEC helper (_TIE_VEC off, _CAND_VEC on): the step-4 _tie_cand_index_vec
    row-major tt/pp positions (np.nonzero row-major, ascending within a row), sliced by per-row cumulative boundaries -> a per-row
    (tt, pp) tuple list identical in order/values/carrier to the row-loop's per (flatnonzero ascending .tolist()):
    elements are python int lists (.tolist()), so _tie_refine_host needs zero adaptation
    (its if tt:/if pp: and integer indexing are written with list semantics; numpy 2.x truth-testing an empty array
    raises, so arrays are not passed). Pure numpy + sliced tolist."""
    n_tt, n_pp = ci["n_tt"], ci["n_pp"]
    tt_vals, pp_vals = ci["tt_vals"], ci["pp_vals"]
    tt_edges = np.concatenate(([0], np.cumsum(n_tt)))
    pp_edges = np.concatenate(([0], np.cumsum(n_pp)))
    return [(tt_vals[tt_edges[i]:tt_edges[i + 1]].tolist(),
             pp_vals[pp_edges[i]:pp_edges[i + 1]].tolist())
            for i in range(int(n_tt.shape[0]))]


def _cand_dev_ci(tie_rows, n_tt_all, n_pp_all, tt_pos, cidx_sf, pp_pos,
                 cidx_pp, tt_val=None, pp_val=None) -> dict:
    """host-side ci assembly: the three in-graph kernels' outputs (all B rows compacted row-major, padded rows included) -> a
    tie-row subset candidate index dict -- same keys/order/values as _tie_cand_index_vec(SWc, PVc, vmc, npcc, foc,
    iuc, juc): tt_rows/pp_rows are tie-row local indices (0..t-1; the T gather's tr[r_idx] global mapping matches the live path),
    and the c_idx values are resolved from the kernels' in-kernel np_cols/fo reads
    (= npcc[tt_rows, tt_vals] / foc[pp_rows, iu/ju[pp_vals]]); the extra keys
    tt_val/pp_val = candidate values (the SW/PV hit values returned f64 bit-faithful). Pure numpy small arrays
    (<= cap, ~25KB scale); inputs are [:tot] slices of the all-rows compacted arrays, the caller guaranteeing no bucket overflow
    (overflow first goes through the _cand_dev_overflows fallback). CPU unit-testable against
    _tie_cand_index_vec and a row-by-row flatnonzero loop."""
    tr = np.asarray(tie_rows, dtype=np.int64)
    t = int(tr.size)
    n_tt_all = np.asarray(n_tt_all, dtype=np.int64)
    n_pp_all = np.asarray(n_pp_all, dtype=np.int64)
    n_tt = n_tt_all[tr]
    n_pp = n_pp_all[tr]
    # all-rows compacted arrays -> tie-row segment extraction (variable-length segment gather; rows ascending within row-major ->
    # element-for-element equal to np.nonzero(mask[tie rows]))
    off_tt = np.zeros(n_tt_all.shape[0], dtype=np.int64)
    off_pp = np.zeros(n_pp_all.shape[0], dtype=np.int64)
    if n_tt_all.shape[0] > 1:
        np.cumsum(n_tt_all[:-1], out=off_tt[1:])
        np.cumsum(n_pp_all[:-1], out=off_pp[1:])

    def _sel(starts_all, counts_tie):
        tot = int(counts_tie.sum())
        idx = np.zeros(0, dtype=np.int64)
        if tot:
            base = np.zeros(t, dtype=np.int64)
            if t > 1:
                np.cumsum(counts_tie[:-1], out=base[1:])
            idx = (np.repeat(starts_all[tr], counts_tie)
                   + np.arange(tot, dtype=np.int64)
                   - np.repeat(base, counts_tie))
        return idx

    idx_tt = _sel(off_tt, n_tt)
    idx_pp = _sel(off_pp, n_pp)
    tt_rows = np.repeat(np.arange(t, dtype=np.int64), n_tt)
    pp_rows = np.repeat(np.arange(t, dtype=np.int64), n_pp)
    tt_vals = tt_pos[idx_tt].astype(np.int64)
    pp_vals = pp_pos[idx_pp].astype(np.int64)
    # ---- below, the same code order as _tie_cand_index_vec (the in-row tt segment + the pair segment pair-adjacent) ----
    z = np.zeros(t, dtype=np.int64)
    tt_start, pp_start, row_run = z.copy(), z.copy(), z.copy()
    if t > 1:
        np.cumsum(n_tt[:-1], out=tt_start[1:])
        np.cumsum(n_pp[:-1], out=pp_start[1:])
        np.cumsum((n_tt + 2 * n_pp)[:-1], out=row_run[1:])
    ncand = int(n_tt.sum() + 2 * n_pp.sum())
    r_idx = np.zeros(ncand, dtype=np.int64)
    c_idx = np.zeros(ncand, dtype=np.int64)
    if tt_rows.size:
        k = np.arange(tt_rows.size, dtype=np.int64)
        p_sf = row_run[tt_rows] + (k - tt_start[tt_rows])       # the in-row tt segment
        r_idx[p_sf] = tt_rows
        c_idx[p_sf] = cidx_sf[idx_tt].astype(np.int64)
    if pp_rows.size:
        k2 = np.arange(pp_rows.size, dtype=np.int64)
        base = (row_run[pp_rows] + n_tt[pp_rows]
                + 2 * (k2 - pp_start[pp_rows]))                 # the in-row pair segment
        r_idx[base] = pp_rows
        c_idx[base] = cidx_pp[2 * idx_pp].astype(np.int64)
        r_idx[base + 1] = pp_rows
        c_idx[base + 1] = cidx_pp[2 * idx_pp + 1].astype(np.int64)
    ci = {"tt_rows": tt_rows, "tt_vals": tt_vals, "pp_rows": pp_rows,
          "pp_vals": pp_vals, "n_tt": n_tt, "n_pp": n_pp,
          "tt_start": tt_start, "pp_start": pp_start, "row_run": row_run,
          "r_idx": r_idx, "c_idx": c_idx}
    if tt_val is not None:
        ci["tt_val"] = np.asarray(tt_val)[idx_tt]
    if pp_val is not None:
        ci["pp_val"] = np.asarray(pp_val)[idx_pp]
    return ci


def _cand_dev_overflows(n_tt_all, n_pp_all, cap) -> bool:
    """pathological bound check: when the all-row hit total (padded rows included, conservative) exceeds the bucket cap, the scatter kernel
    has mask-truncated (the lists are incomplete, memory-safe) -> fall back to the live full path (at this moment prefetch's pool
    data has not yet been overwritten by replay(i), so fallback correctness is unchanged; counted in _CAND_DEV_FALLBACKS)."""
    return int(np.asarray(n_tt_all).sum()) > int(cap) \
        or int(np.asarray(n_pp_all).sum()) > int(cap)


def _async_tpin(P, ncand: int, slot: int | None = None):
    """Pinned D2H buffer for the T column pack (cached in the pool as 2^k capacity buckets; rw is fixed per geometry). When ncand
    exceeds the bucket ceiling (pathological tie scale, measured in the thousands), degrade to an exact-size one-shot allocation; correctness
    unchanged. The bucket cache lives in the pool -> the pinned lifetime matches the pool's (held by the module-level _GRAPH_POOLS reference).
    slot != None (candidate B threading): the bucket dict is per-slot private (prefetch writes / finalize reads concurrent across
    threads; a shared bucket would be overwritten by the next chunk's prefetch); slot=None = a shared singleton."""
    rw = P["geo"][2]
    if slot is None:
        buckets = P.setdefault("async_Tpin", {})
    else:
        tls = P.setdefault("async_Tpin_tls", [])
        while len(tls) <= slot:                 # slot count grows at runtime (runner arm switch) -> backfill slots
            tls.append({})
        buckets = tls[slot]
    ncand = int(ncand)
    if ncand <= (1 << 16):
        cap = 1 << max(6, (ncand - 1).bit_length())
        buf = buckets.get(cap)
        if buf is None:
            buf = torch.empty(cap, rw, dtype=torch.int64, pin_memory=True)
            buckets[cap] = buf
        return buf
    return torch.empty(ncand, rw, dtype=torch.int64, pin_memory=True)


def _async_pin_pool(P, slot: int | None = None) -> dict:
    """The geometry pool's pinned tie-row readback buffer (up to the pool capacity P["bmax"] rows, used as [:t] slices;
    SWc/npcc (bmax,n) f64/i64 ≈ 5.7MB@128 / 11.4MB@256 each, x2 geometries, resident in the pool).
    with _ASYNC_PACK on (items 5/6) switch back to the single-block packed buffer (_async_pinpack_pool).
    slot != None (candidate B threading): the dict is per-slot private (prefetch writes / finalize reads numpy
    views concurrent across threads; a shared singleton would be overwritten by prefetch(i+1)); slot=None = a shared singleton."""
    if slot is None:
        pin = P.get("async_pin")
        if pin is not None:
            return pin
    else:
        tls = P.setdefault("async_pin_tls", {})
        pin = tls.get(slot)
        if pin is not None:
            return pin
    m, W, rw, n, C, order = P["geo"]
    B = P["bmax"]
    OW = min(order, n)
    npair = OW * (OW - 1) // 2
    pin = {
        "SWc": torch.empty(B, n, dtype=torch.float64, pin_memory=True),
        "PVc": torch.empty(B, npair, dtype=torch.float64, pin_memory=True),
        "vmc": torch.empty(B, dtype=torch.float64, pin_memory=True),
        # npcc/foc width follows the source (the int16 arm halves the moved bytes; same dtype as the source = pure D2H)
        "npcc": torch.empty(B, n, dtype=_npcols_dtype(n), pin_memory=True),
        "foc": torch.empty(B, OW, dtype=_npcols_dtype(n), pin_memory=True),
        "usdc": torch.empty(B, m, dtype=torch.bool, pin_memory=True),
        "pivc": torch.empty(B, m, dtype=torch.int64, pin_memory=True),
        "x0rc": torch.empty(B, m, dtype=torch.bool, pin_memory=True),
    }
    if slot is None:
        P["async_pin"] = pin
    else:
        tls[slot] = pin
    return pin


# --------------------------------------------------------------------------- #
# Device-side candidate extraction pool assets (_CAND_DEV): device static buffers (written by the   #
# capture body, rewritten on replay, pool-resident) + a host pinned mirror + refinement small-piece row gather buffers.  #
# --------------------------------------------------------------------------- #
def _cand_dev_pool(P) -> dict:
    """in-graph candidate extraction device buffers (pool-resident; preallocated by the capture body's warm-up first call --
    the same laziness as P["piinv"], the device taken from P["llr"].device): n_tt/n_pp (B,) i32 row counts;
    tt_off/pp_off (B,) i32 row base offsets; tt_pos/tt_val/cidx_sf (cap,) i32/f64/i32
    single-flip segment compaction; pp_pos/pp_val (cap,) and cidx_pp (2*cap,) i32 pair segment (columns
    pair-adjacent = the Run row order). cap = the _CAND_DEV_CAP bucket ceiling (beyond it the scatter kernel mask-truncates + the host
    count triggers the live full-path fallback; memory-safe / correctness unchanged)."""
    cdv = P.get("cdev")
    if cdv is not None:
        return cdv
    dev = P["llr"].device
    B, cap = P["bmax"], int(_CAND_DEV_CAP)
    cdv = {
        "cap": cap,
        "n_tt": torch.empty(B, dtype=torch.int32, device=dev),
        "n_pp": torch.empty(B, dtype=torch.int32, device=dev),
        "tt_off": torch.empty(B, dtype=torch.int32, device=dev),
        "pp_off": torch.empty(B, dtype=torch.int32, device=dev),
        "tt_pos": torch.empty(cap, dtype=torch.int32, device=dev),
        "tt_val": torch.empty(cap, dtype=torch.float64, device=dev),
        "cidx_sf": torch.empty(cap, dtype=torch.int32, device=dev),
        "pp_pos": torch.empty(cap, dtype=torch.int32, device=dev),
        "pp_val": torch.empty(cap, dtype=torch.float64, device=dev),
        "cidx_pp": torch.empty(2 * cap, dtype=torch.int32, device=dev),
    }
    P["cdev"] = cdv
    return cdv


def _cand_dev_pin(P, slot: int | None = None) -> dict:
    """candidate extraction host pinned mirror: the full-width n_tt/n_pp (2KB) D2H first to fix the totals;
    the lists D2H as exactly-sized slices by total (~25KB scale). Pool-resident; reused serially by prefetch -- the ci assembly's
    numpy outputs are fancy-indexing copies (not views), so the next chunk's prefetch overwrite is safe.
    slot != None (candidate B threading): per-slot private (prefetch writes concurrent with in-flight finalize reads);
    slot=None = a shared singleton (threading off)."""
    if slot is None:
        cdp = P.get("cdev_pin")
        if cdp is not None:
            return cdp
    else:
        tls = P.setdefault("cdev_pin_tls", {})
        cdp = tls.get(slot)
        if cdp is not None:
            return cdp
    B, cap = P["bmax"], int(_CAND_DEV_CAP)
    cdp = {
        "n_tt": torch.empty(B, dtype=torch.int32, pin_memory=True),
        "n_pp": torch.empty(B, dtype=torch.int32, pin_memory=True),
        "tt_pos": torch.empty(cap, dtype=torch.int32, pin_memory=True),
        "tt_val": torch.empty(cap, dtype=torch.float64, pin_memory=True),
        "cidx_sf": torch.empty(cap, dtype=torch.int32, pin_memory=True),
        "pp_pos": torch.empty(cap, dtype=torch.int32, pin_memory=True),
        "pp_val": torch.empty(cap, dtype=torch.float64, pin_memory=True),
        "cidx_pp": torch.empty(2 * cap, dtype=torch.int32, pin_memory=True),
    }
    if slot is None:
        P["cdev_pin"] = cdp
    else:
        tls[slot] = cdp
    return cdp


def _cand_retain_pin(P, slot: int | None = None) -> dict:
    """small-piece pinned row gather buffers still needed by refinement (refine as-is): usdc/pivc/x0rc
    small pieces as before + vmc (2KB) + npcc/foc (mandatory inputs for _tie_refine_host(_vec)'s Px scatter / winner column rebuild,
    refine as-is -> cannot be cut). SWc/PVc are not carried (candidate indices + candidate values stay
    in-graph); npcc/foc dtype follows the source (int16 on the _NPC_INT16 arm, the same
    int16 convention). The device-side candidate path is independent of _ASYNC_PACK (the packed whole segment includes SWc/PVc/npcc full-width
    -- conflicting with its reduction goal; with it on, this pool takes over those 6 pieces).
    slot != None (candidate B threading): per-slot private (prefetch writes concurrent with in-flight finalize reads of
    numpy views); slot=None = a shared singleton (threading off)."""
    if slot is None:
        pin = P.get("cdev_retain_pin")
        if pin is not None:
            return pin
    else:
        tls = P.setdefault("cdev_retain_pin_tls", {})
        pin = tls.get(slot)
        if pin is not None:
            return pin
    m, W, rw, n, C, order = P["geo"]
    B = P["bmax"]
    OW = min(order, n)
    pin = {
        "vmc": torch.empty(B, dtype=torch.float64, pin_memory=True),
        "npcc": torch.empty(B, n, dtype=_npcols_dtype(n), pin_memory=True),
        "foc": torch.empty(B, OW, dtype=_npcols_dtype(n), pin_memory=True),
        "usdc": torch.empty(B, m, dtype=torch.bool, pin_memory=True),
        "pivc": torch.empty(B, m, dtype=torch.int64, pin_memory=True),
        "x0rc": torch.empty(B, m, dtype=torch.bool, pin_memory=True),
    }
    if slot is None:
        P["cdev_retain_pin"] = pin
    else:
        tls[slot] = pin
    return pin


# --------------------------------------------------------------------------- #
# async write-back multi-buffer pool (one pinned staging + device relay set per slot).                   #
# --------------------------------------------------------------------------- #


def _async_wb_pool(P, slot: int, dev) -> tuple:
    """Write-back multi-buffering (slot count = _ASYNC_SLOTS): each slot gets a pinned host staging set +
    a device relay (only pinned H2D is truly async; pageable H2D force-syncs the stream first, destroying the
    overlap). Pinned is per-slot -- chunk j's H2D queues on the stream until after replay(j+1),
    and the host only rewrites the same slot buffer at iter j+S+1 (after waiting on E_(j+S), which is later than H2D(j)),
    so there is no overwrite race (S = the slot count >= 2; depth only ever grows)."""
    n = P["geo"][3]
    B = P["bmax"]
    wb_pin = P.setdefault("async_wb", [None] * _ASYNC_SLOTS)
    wb_dev = P.setdefault("async_wbd", [None] * _ASYNC_SLOTS)
    while len(wb_pin) < _ASYNC_SLOTS:          # slot count grows at runtime (runner arm switch) -> backfill slots
        wb_pin.append(None)
        wb_dev.append(None)
    if wb_pin[slot] is None:
        wb_pin[slot] = {
            "tr": torch.empty(B, dtype=torch.int64, pin_memory=True),
            "kind": torch.empty(B, dtype=torch.int64, pin_memory=True),
            "bw": torch.empty(B, dtype=torch.float64, pin_memory=True),
            "mg": torch.empty(B, dtype=torch.float64, pin_memory=True),
            "dec": torch.empty(B, n, dtype=torch.bool, pin_memory=True),
        }
        wb_dev[slot] = {
            "tr": torch.empty(B, dtype=torch.int64, device=dev),
            "kind": torch.empty(B, dtype=torch.int64, device=dev),
            "bw": torch.empty(B, dtype=torch.float64, device=dev),
            "mg": torch.empty(B, dtype=torch.float64, device=dev),
            "dec": torch.empty(B, n, dtype=torch.bool, device=dev),
        }
    return wb_pin[slot], wb_dev[slot]


# ------------------------------------------------------------------ #
# module entry: the 42-shape wrapper                                         #
# ------------------------------------------------------------------ #
class OsdGpu:
    """Batch module for the 42 OSD-CS subproblems (see the module header docstring for interface and usage)."""

    def __init__(self, shapes, priors, *, order=OSD_ORDER_DEFAULT, device="cuda"):
        t0 = time.perf_counter()
        self.device = torch.device(device)
        self.order = int(order)
        self.n_shapes = len(shapes)
        if len(priors) != self.n_shapes:
            raise ValueError("priors length must equal shapes")
        self.shape_keys = [matrix_key(s) for s in shapes]
        uniq: dict[str, int] = {}
        for k in self.shape_keys:
            if k not in uniq:
                uniq[k] = len(uniq)
        self.key_to_sid = dict(uniq)
        self.sids = [uniq[k] for k in self.shape_keys]         # 42 -> internal sids
        self.shapes_: dict[int, _OsdShape] = {}
        first_idx: dict[str, int] = {}
        for i, k in enumerate(self.shape_keys):
            first_idx.setdefault(k, i)
        for k, sid in uniq.items():
            i = first_idx[k]
            sh = _OsdShape(shapes[i], priors[i], order=self.order,
                           device=self.device)
            self.shapes_[sid] = sh
        self.n_distinct = len(uniq)
        self.build_s = time.perf_counter() - t0

    def _shape_of(self, shape_id: int) -> _OsdShape:
        return self.shapes_[self.sids[int(shape_id)]]

    def decode_group(self, shape_id: int, llr, syn, x_init=None,
                     chunk_rows: int = 256) -> dict:
        """Batch decode of one (distinct) shape; shape_id = an index into the constructor's shapes (indices sharing a matrix,
        such as same/aug, are equivalent). x_init (optional, a BP hard-decision initial guess): accepted but ignored -- the vendor
        OSD-CS semantics consume only the BP soft-output llr (in column order) and the syndrome, not an initial guess (loose-contract interface compatibility).
        Returns a dict: decoding (B,n) bool / feasible (B,) bool / weight (B,) f64 /
        best_kind 0/1/2 / rank / k_np / margin (device tensors)."""
        if x_init is not None:
            log("note: x_init accepted but ignored (OSD-CS semantics use no initial guess,"
                "see the vendor osd.hpp decode(syndrome, log_prob_ratios))")
        return self._shape_of(shape_id).decode(llr, syn, chunk_rows=chunk_rows)

    def decode_batch(self, groups: dict, chunk_rows: int = 256) -> dict:
        """groups = {shape_id: (llr, syn[, x_init])} (numpy/torch both fine; the tuple's last slot,
        an optional x_init, is accepted but ignored) -> {shape_id: decode_group result}; with the concatenated keys
        shape_ids / decoding_all / feasible_all attached (row order = groups iteration order, flattened)."""
        out = {}
        ids, decs, feas = [], [], []
        for sid_key, payload in groups.items():
            llr, syn = payload[0], payload[1]
            x_init = payload[2] if len(payload) > 2 else None
            r = self.decode_group(sid_key, llr, syn, x_init=x_init,
                                  chunk_rows=chunk_rows)
            out[sid_key] = r
            ids.append(torch.full((r["decoding"].shape[0],), int(sid_key),
                                  dtype=torch.int64, device=r["decoding"].device))
            decs.append(r["decoding"])
            feas.append(r["feasible"])
        if decs:
            out["shape_ids"] = torch.cat(ids)
            out["decoding_all"] = torch.cat(decs)
            out["feasible_all"] = torch.cat(feas)
        return out

    # ---------------- CPU/GPU async pipeline (the production path) ---------------- #
    @torch.no_grad()
    def decode_groups_async(self, groups, chunk_rows: int = 256) -> list:
        """Whole-batch (the production 22-group order) CPU/GPU async pipeline decode. groups = [(shape_id, llr,
        syn), ...] (the order = the production _osd_rescue/replay benchmark enumeration order) -> an aligned list; each group's
        dict matches decode_group (decoding/feasible/weight/best_kind/rank/k_np/
        margin; tensors are freshly allocated per group, row order = that group's row order; values bitwise-equal to the live per-group path).

        Mechanism (design evidence in out/osd_async_profile.json; unlike the GPU-GPU two-stream inter-batch pipeline
        falsified by out/stream_probe.json -- a hardware-level dead end where saturated kernels cannot co-reside, while this one's
        CPU side occupies no SMs and WDDM supports it natively): 2 graphs per geometry (slot double buffering; graph-tail flag + the 7
        outputs into slot-private staging); the stream-order chain copy(i)->replay(slot i%2)->flag D2H(i)->
        E_i; host finalize(i-1) (row gather->pinned D2H->numpy refinement + pure-host reconstruction->pinned
        H2D write-back to the slot staging->group row-region copy) runs parallel to replay(i). Depth 1 (2 slots)
        suffices: host finalize ~19.9ms/chunk < graph replay 48.3ms/chunk.

        Fallback (counted honestly in _ASYNC_FALLBACKS, monitored by the benchmarks): non-cuda /
        chunk_rows != 256 / m>512 / W>160 -> per-group decode_group (same semantics and bitwise output,
        only the overlap benefit is lost). On a mid-async exception: torch.cuda.synchronize drains the stream, then re-raise (no
        dangling pending operations; the pools/graphs stay safely reusable on the exception path)."""
        global _ASYNC_FALLBACKS
        groups = list(groups)
        if not groups:
            return []
        cr = max(1, int(chunk_rows))
        # Graph capacity is always _GRAPH_BMAX (=256, a constant).
        slots_req = int(_ASYNC_SLOTS)
        bm = _active_bmax()
        if cr > bm:
            cr = bm
        if int(chunk_rows) == 256 and cr < bm:
            cr = bm
        usable = cr == bm
        plans, results = [], []
        for sid, llr, syn in groups:
            sh = self._shape_of(sid)
            if not (usable and sh.dev.type == "cuda" and sh.m <= 512
                    and sh.W <= 160):
                usable = False
            llr_t = sh._to_llr_tensor(llr)
            syn_t = sh._to_syn_tensor(syn)
            B = int(llr_t.shape[0])
            if B == 0:
                results.append(self.decode_group(sid, llr, syn,
                                                 chunk_rows=chunk_rows))
                continue
            outs = {
                "decoding": torch.empty(B, sh.n, dtype=torch.bool,
                                        device=sh.dev),
                "feasible": torch.empty(B, dtype=torch.bool, device=sh.dev),
                "weight": torch.empty(B, dtype=torch.float64, device=sh.dev),
                "best_kind": torch.empty(B, dtype=torch.int64, device=sh.dev),
                "rank": torch.empty(B, dtype=torch.int64, device=sh.dev),
                "k_np": torch.empty(B, dtype=torch.int64, device=sh.dev),
                "margin": torch.empty(B, dtype=torch.float64, device=sh.dev),
            }
            results.append(outs)
            for c0 in range(0, B, cr):
                plans.append({
                    "gi": len(results) - 1, "c0": int(c0),
                    "Bc": int(min(cr, B - c0)), "sh": sh,
                    "lc": llr_t[c0:c0 + cr].contiguous(),
                    "sc": syn_t[c0:c0 + cr].contiguous(), "outs": outs})
        if not usable:
            _ASYNC_FALLBACKS += 1
            log("osd_async: preconditions unmet (cuda/"
                "chunk_rows=256/m<=512/W<=160); the whole batch falls back to the live per-group path (semantics unchanged,"
                "only the overlap benefit is lost)")
            return [self.decode_group(sid, llr, syn, chunk_rows=chunk_rows)
                    for sid, llr, syn in groups]
        # Capture hoisted: all (geo, slot) graphs captured BEFORE the pipeline starts (by design: capture happens once).
        # The capture body's side-stream warm-up fully overwrites the shared pool A/T/used/piv_col -- capturing for the first time
        # mid-pipeline would destroy a pending chunk's not-yet-gathered readable state.
        warmed = set()
        for pl in plans:
            if id(pl["sh"]) in warmed:
                continue
            warmed.add(id(pl["sh"]))
            for slot in range(slots_req):                # slot count = the requested value
                P, _ = self._async_pool_rec(pl["sh"], slot)
        if plans:
            # kernel JIT warm-up (a minimal dummy launch so the compile cache hits the production arguments; run once on the main
            # thread during pool setup, sparing the pipeline's first chunk a compile stall).
            from route2production_gpu.osd.osd_tie_dev import tie_dev_warmup
            tie_dev_warmup(plans[0]["sh"].dev)
        try:
            self._async_run_chunks(plans, slots_req)
        except Exception:
            device_sync()                     # drain the stream: no dangling pending operations
            raise                             # a stale count would cause a spurious fallback next run; zeroing is cleaner)
        return results

    def _async_run_chunks(self, plans, slots: int | None = None) -> None:
        """The whole-batch chunk pipeline main loop (groups butt-joined; group order / in-group row-block order match the live replay).
        slots = the slot count (default _ASYNC_SLOTS) -- slot rotation and events/graphs/stage/wb all follow this value.
        Each iteration i:
        1) [i>0] _async_prefetch (chunk i-1: wait on E_(i-1), read the flag -> row/column gather +
        pinned D2H, enqueued BEFORE replay(i) dispatches -- the pool data must leave the GPU before replay(i)
        overwrites it) 2) dispatch copy(i) + replay(slot i%S) + flag D2H(i) + E_i
        3) [i>0] _async_finalize (chunk i-1: numpy refinement + pure-host reconstruction + write-back + the group-level
        row-region copy; parallel to replay(i), inline on the main thread). The loop tail finishes the last block's steps 1/3.
        Everything enqueues on the same main stream; stream order is the correctness (with S>=2, slot reuse depth grows with S,
        the race bound only ever loosens)."""
        S = _ASYNC_SLOTS if slots is None else max(2, int(slots))
        stream = torch.cuda.current_stream()
        ev_flag = [torch.cuda.Event() for _ in range(S)]
        ev_data = torch.cuda.Event()
        pending = None                            # the chunk awaiting steps 1/3 (= i-1)
        for i, pl in enumerate(plans):
            slot = i % S
            sh = pl["sh"]
            P, rec = self._async_pool_rec(sh, slot)
            pl.update({"P": P, "rec": rec, "slot": slot, "ev": ev_flag[slot],
                       "ev_data": ev_data, "fin_stream": stream})
            if pending is not None:
                self._async_prefetch(pending)        # ① gather(i−1)
            if P["cur_shape"] != sh.key:             # per-shape constants (same as the live path)
                P["M0"].copy_(sh.M0_t)
                P["cls"].copy_(sh.cls_col_t)
                P["wlog"].copy_(sh.w_log_t)
                P["cur_shape"] = sh.key
            # per-column weight pool refresh -- changed to
            # an unconditional call per plan (also fixing B6: stale wfull on the pool-reuse/key-drift paths;
            # internally compared by the wfull_shape key, zero H2D on the regular path, the cost is just
            # one dict comparison). Stream order: after the previous chunk's refinement kernel, before this
            # chunk's replay -> no race on the constants.
            from route2production_gpu.osd.osd_tie_dev import tie_dev_set_wfull
            tie_dev_set_wfull(P, sh)
            Bc = pl["Bc"]
            P["llr"][:Bc].copy_(pl["lc"])            # ② copy(i)
            P["syn"][:Bc].copy_(pl["sc"])
            rec["graph"].replay()                    # replay(slot i%S)
            rec["flag_pin"][:Bc].copy_(P["tie_flag"][:Bc], non_blocking=True)
            ev_flag[slot].record(stream)             # E_i
            if pending is not None:
                self._async_finalize(pending)        # steps 3/4 host finalize (i-1), inline
            pending = pl
        if pending is not None:                      # the last block has no successor; finish it at the loop tail
            self._async_prefetch(pending)
            self._async_finalize(pending)

    def _async_pool_rec(self, sh, slot):
        """Geometry pool + multi-buffered graph rec (the graph key = (geo, bmax, GE form, parameters, slot); a kernel
        form/thread-parameter/capacity change -> a new key recaptures; disjoint from the live _GRAPH_RECS gpost keys)."""
        geo = (sh.m, sh.W, sh.rw, sh.n, sh.n_cls, sh.order)
        bmax = _active_bmax()
        P = _GRAPH_POOLS.get((geo, bmax))
        if P is None:
            P = _new_graph_pool(geo, sh.dev, bmax)
            _GRAPH_POOLS[(geo, bmax)] = P
        gkey = (geo, bmax, (("res")),
                (_GE_THREADS, _GE_NATIVE_CHK),
                (("res10f"), _GE_THREADS,
                 0),
                "npsc",
                "mvf",
                "tb2v2",
                "np64",
                "cdv",
                "minf",
                # A1: the NOSYNC flag joins gkey (same convention as the "minf"/"mnfc" segments;
                # the tie kernel is out-of-graph eager and the graph body itself does not contain it; the segment exists so a flag flip
                # recaptures pools/graphs wholesale, ruling out any form mixing or staging residue)
                "syncnos")
        rec = _ASYNC_RECS.get((gkey, slot))
        if rec is None:
            rec = sh._capture_chunk_graph_async(P, slot)
            _ASYNC_RECS[(gkey, slot)] = rec
        return P, rec

    def _async_prefetch(self, p) -> None:
        """1) chunk j (=i-1) finalize-data prefetch (called before replay(i) dispatches): wait on E_j ->
        read the pinned flag for the tie-row set (the tie path hits every chunk in practice) -> the 8-tensor row gather +
        batched pinned D2H -> wait on the D2H (the GPU stream is idle here; the cost = the gather window ~1-2ms)
        -> numpy candidate indices (with step-4 _TIE_VEC on = batched; otherwise per-row, same convention) -> the T[tr,*] column
        gather + pinned D2H (capacity-bucket cached). All enqueued before replay(i) -- the pool/graph-private
        state is overwritten by replay(i), so the data must leave the GPU first (a hard dependency)."""
        B, sh, P, rec = p["Bc"], p["sh"], p["P"], p["rec"]
        p["ev"].synchronize()
        pslot = None   # candidate B: per-slot pinned copies
        flag = rec["flag_pin"][:B].numpy()
        tie_rows = np.flatnonzero(flag).tolist()
        p["tie_rows"] = tie_rows
        if not tie_rows:
            return
        t = len(tie_rows)
        dev = sh.dev
        st = rec["state"]
        tr = torch.as_tensor(tie_rows, dtype=torch.long, device=dev)
        ev = p["ev_data"]
        if P.get('cdev') is not None:
            # device-side tie refinement -- the count D2H decides bucket overflow; without overflow, upload tr and
            # eager-launch the refinement kernel on the main stream (E_j is synced and replay(i) not yet dispatched ->
            # the kernel's stream order = after replay(j), before replay(i), so the pool-data read dependency holds; at µs scale
            # it stays off the critical path). finalize takes the kernel arm (only the group row-region copy remains). On overflow ->
            # returns False and falls through to the live cdev/gather path (this chunk takes the host path; counted in
            # _TIE_DEV_FALLBACKS; the pool data is not yet overwritten by replay(i) -> the fallback is correct).
            from route2production_gpu.osd.osd_tie_dev import tie_dev_prefetch_launch
            if tie_dev_prefetch_launch(p, B, sh, P, rec, tie_rows, t, ev):
                return
        if P.get('cdev') is not None:
            # device-side candidate extraction: read the in-graph compacted small pieces (the count first fixes the totals ->
            # exactly-sized list slices ≈ 25KB) + refinement small-piece row gather; the SW/PV/npcc full-width
            # transfers and the host flatnonzero scan loop disappear. Pathological overflow -> returns None to fall back to
            # the live full path (the code below unchanged = the fallback body; the pool data is not yet overwritten by replay(i)
            # at this point, fallback correctness unchanged; counted in _CAND_DEV_FALLBACKS).
            got = self._async_prefetch_cdev(p, B, sh, P, rec, tie_rows, t, tr,
                                            ev)
            if got is not None:
                (r_idx, c_idx, per, ci, vmc, npcc, foc, usdc_t, pivc_t,
                 x0rc_t) = got
                ncand = int(r_idx.size)
                p["per"], p["t"], p["ncand"], p["ci"] = per, t, ncand, ci
                # SWc/PVc carriers: refine (with _TIE_VEC = given ci / otherwise given per-row per) only
                # reads shape[0]; candidate values come back via the kernel's columns (ci["tt_val"]/["pp_val"]);
                # the CPU self-check (scripts/osd_canddev_cpu.py) cross-checks against real SWc/PVc bitwise-
                # identically, backing this convention.
                p["SWc"], p["PVc"], p["vmc"] = vmc.reshape(t, 1), \
                    vmc.reshape(t, 1), vmc
                p["npcc"], p["foc"] = npcc, foc
                p["usdc_t"], p["pivc_t"], p["x0rc_t"] = usdc_t, pivc_t, x0rc_t
                if ncand:
                    r_dev = torch.as_tensor(r_idx, device=dev)
                    c_dev = torch.as_tensor(c_idx, dtype=torch.long, device=dev)
                    Tw = st["T"][tr[r_dev], c_dev]               # T[tr,*] column gather
                    Tpin = _async_tpin(P, ncand, pslot)
                    Tpin[:ncand].copy_(Tw, non_blocking=True)
                    p["Tpin"] = Tpin
                    ev.record(torch.cuda.current_stream())       # the finalize side waits on this D2H
                return
        pin = _async_pin_pool(P, pslot)
        for k, src in (("SWc", st["SW"][tr]), ("PVc", st["PV"][tr]),
                       ("vmc", st["vmin_row"][tr]),
                       ("npcc", st["np_cols"][tr]), ("foc", st["fo"][tr]),
                       ("usdc", st["used"][tr]),
                       ("pivc", st["piv_col"][tr]),
                       ("x0rc", st["x0_rows"][tr])):
            pin[k][:t].copy_(src, non_blocking=True)     # row gather + pinned D2H
        ev.record(torch.cuda.current_stream())
        ev.synchronize()    # stream residue = the previous finalize's write-back/row-region copy (millisecond scale)
                            # + this round's gather window ~1-2ms (a data dependency, counted on the critical path)
        vmc = pin["vmc"][:t].numpy() + 1e-9              # the +tol stays in numpy (IEEE-identical value)
        SWc, PVc = pin["SWc"][:t].numpy(), pin["PVc"][:t].numpy()
        npcc, foc = pin["npcc"][:t].numpy(), pin["foc"][:t].numpy()
        usdc_t = pin["usdc"][:t].numpy()
        pivc_t = pin["pivc"][:t].numpy()
        x0rc_t = pin["x0rc"][:t].numpy()
        iuc, juc = rec["iu_np"], rec["ju_np"]
        per, r_idx_l, c_idx_l = [], [], []
        for i in range(t):                               # candidate indices (the refine convention)
            tt = np.flatnonzero(SWc[i] <= vmc[i]).tolist()
            pp = np.flatnonzero(PVc[i] <= vmc[i]).tolist()
            per.append((tt, pp))
            for t2 in tt:
                r_idx_l.append(i); c_idx_l.append(int(npcc[i][t2]))
            for p2 in pp:
                r_idx_l.append(i); c_idx_l.append(int(foc[i][int(iuc[p2])]))
                r_idx_l.append(i); c_idx_l.append(int(foc[i][int(juc[p2])]))
        r_idx = np.asarray(r_idx_l, dtype=np.int64)
        c_idx = np.asarray(c_idx_l, dtype=np.int64)
        ci = None
        ncand = int(r_idx.size)
        p["per"], p["t"], p["ncand"], p["ci"] = per, t, ncand, ci
        p["SWc"], p["PVc"], p["vmc"] = SWc, PVc, vmc
        p["npcc"], p["foc"] = npcc, foc
        p["usdc_t"], p["pivc_t"], p["x0rc_t"] = usdc_t, pivc_t, x0rc_t
        if ncand:
            r_dev = torch.as_tensor(r_idx, device=dev)
            c_dev = torch.as_tensor(c_idx, dtype=torch.long, device=dev)
            Tw = st["T"][tr[r_dev], c_dev]                   # T[tr,*] column gather
            Tpin = _async_tpin(P, ncand, pslot)
            Tpin[:ncand].copy_(Tw, non_blocking=True)
            p["Tpin"] = Tpin
            ev.record(torch.cuda.current_stream())           # the finalize side waits on this D2H

    def _async_prefetch_cdev(self, p, B, sh, P, rec, tie_rows, t, tr, ev):
        """small-piece prefetch: 1) kernel 1's count D2H (2KB) + ev sync -> totals and bucket check
        (_cand_dev_overflows overflow -> None = fall back to the live full path, counted in
        _CAND_DEV_FALLBACKS); 2) kernel 3's exactly-sized list-slice D2H (<= cap, ~25KB scale) + the refinement
        small pieces (vmc/npcc/foc/usdc/pivc/x0rc) row gather enqueued in batch + ev sync ->
        _cand_dev_ci assembly (same keys/order/values as _tie_cand_index_vec) + _per_from_ci
        (the per-row refinement arm; with _TIE_VEC on = None). The two ev sync windows see only residual write-backs
        (millisecond scale) + KB-scale copies; all dispatched before replay(i) (the pool data leaving the GPU is a hard
        dependency, same as the live path). The pinned mirror lives in the pool; the ci assembly's outputs are fancy-indexing copies -> the next
        chunk's prefetch overwrite is safe (the serial order before finalize consumption follows the live discipline)."""
        global _CAND_DEV_FALLBACKS
        pslot = None   # candidate B: per-slot pinned copies
        cdv, cdh = P["cdev"], _cand_dev_pin(P, pslot)
        cdh["n_tt"][:B].copy_(cdv["n_tt"][:B], non_blocking=True)
        cdh["n_pp"][:B].copy_(cdv["n_pp"][:B], non_blocking=True)
        ev.record(torch.cuda.current_stream())
        ev.synchronize()
        n_tt_all = cdh["n_tt"][:B].numpy()
        n_pp_all = cdh["n_pp"][:B].numpy()
        if _cand_dev_overflows(n_tt_all, n_pp_all, cdv["cap"]):
            _CAND_DEV_FALLBACKS += 1
            return None
        tot_tt, tot_pp = int(n_tt_all.sum()), int(n_pp_all.sum())
        st = rec["state"]
        pin = _cand_retain_pin(P, pslot)
        for k, src in (("vmc", st["vmin_row"][tr]),
                       ("npcc", st["np_cols"][tr]), ("foc", st["fo"][tr]),
                       ("usdc", st["used"][tr]),
                       ("pivc", st["piv_col"][tr]),
                       ("x0rc", st["x0_rows"][tr])):
            pin[k][:t].copy_(src, non_blocking=True)         # row gather + D2H
        cdh["tt_pos"][:tot_tt].copy_(cdv["tt_pos"][:tot_tt], non_blocking=True)
        cdh["tt_val"][:tot_tt].copy_(cdv["tt_val"][:tot_tt], non_blocking=True)
        cdh["cidx_sf"][:tot_tt].copy_(cdv["cidx_sf"][:tot_tt],
                                      non_blocking=True)
        cdh["pp_pos"][:tot_pp].copy_(cdv["pp_pos"][:tot_pp], non_blocking=True)
        cdh["pp_val"][:tot_pp].copy_(cdv["pp_val"][:tot_pp], non_blocking=True)
        cdh["cidx_pp"][:2 * tot_pp].copy_(cdv["cidx_pp"][:2 * tot_pp],
                                          non_blocking=True)
        ev.record(torch.cuda.current_stream())
        ev.synchronize()
        ci = _cand_dev_ci(tie_rows, n_tt_all, n_pp_all,
                          cdh["tt_pos"][:tot_tt].numpy(),
                          cdh["cidx_sf"][:tot_tt].numpy(),
                          cdh["pp_pos"][:tot_pp].numpy(),
                          cdh["cidx_pp"][:2 * tot_pp].numpy(),
                          tt_val=cdh["tt_val"][:tot_tt].numpy(),
                          pp_val=cdh["pp_val"][:tot_pp].numpy())
        vmc = pin["vmc"][:t].numpy() + 1e-9              # the +tol stays in numpy (same as the live path)
        per = _per_from_ci(ci)
        return (ci["r_idx"], ci["c_idx"], per, ci, vmc,
                pin["npcc"][:t].numpy(), pin["foc"][:t].numpy(),
                pin["usdc"][:t].numpy(), pin["pivc"][:t].numpy(),
                pin["x0rc"][:t].numpy())


    def _async_finalize(self, p) -> None:
        """3/4) chunk j (=i-1) host finalize (parallel to replay(i); everything stream-ordered, zero forced
        syncs): wait on the tie data D2H (E is later than the gather, earlier than replay(i) completing) -> pure-host refinement
        + reconstruction (per-row _tie_refine_host) -> pinned write-back + H2D + index_copy_ scatter into the slot
        j%S staging (best_kind/best_w/margin/dec tie rows; feasible/rank/k_np and non-tie
        rows keep the graph-tail staged values as final) 4) slot staging -> the group-level output row region (stream order guarantees
        this happens before replay(j+S) rewrites this slot). Inline on the main thread."""
        sh, P, rec = p["sh"], p["P"], p["rec"]
        Bc, slot = p["Bc"], p["slot"]
        stg = P["async_stage"][slot]
        outs, c0 = p["outs"], p["c0"]
        tie_rows = p.get("tie_rows") or []
        if p.get('tiedev'):
            pass    # the refinement kernel already wrote the stg rows directly in the prefetch phase (best_kind/
                    # best_w/margin/dec, stream order = after replay(j); with it off, this branch is never entered)
        elif tie_rows:
            p["ev_data"].synchronize()   # the T column-pack D2H is complete (replay(i) still running)
            t, ncand = p["t"], p["ncand"]
            m, n = sh.m, sh.n
            if ncand:
                Twc = p["Tpin"][:ncand].numpy()
                Run = ((Twc[:, :, None] >> np.arange(64)[None, None, :]) & 1
                       ).astype(bool).reshape(ncand, -1)[:, :m]
            else:
                Run = np.zeros((0, m), dtype=bool)
            kinds, bws, mgs, dec_rows = _tie_refine_host(
                p["per"], Run,
                p["SWc"], p["PVc"], p["vmc"], p["npcc"], p["foc"],
                p["usdc_t"], p["pivc_t"], p["x0rc_t"], rec["iu_np"],
                rec["ju_np"], sh.w_full_np, n, m)
            pin = _async_pin_pool(P, None)
            wbp, wbd = _async_wb_pool(P, slot, sh.dev)
            wbp["tr"][:t].copy_(torch.as_tensor(np.asarray(tie_rows,
                                                           dtype=np.int64)))
            wbp["kind"][:t].copy_(torch.as_tensor(np.asarray(kinds,
                                                             dtype=np.int64)))
            wbp["bw"][:t].copy_(torch.as_tensor(np.asarray(bws,
                                                            dtype=np.float64)))
            wbp["mg"][:t].copy_(torch.as_tensor(np.asarray(mgs,
                                                            dtype=np.float64)))
            wbp["dec"][:t].copy_(torch.from_numpy(dec_rows))
            for k in ("tr", "kind", "bw", "mg", "dec"):  # pinned H2D (truly async)
                wbd[k][:t].copy_(wbp[k][:t], non_blocking=True)
            trd = wbd["tr"][:t]
            stg["best_kind"].index_copy_(0, trd, wbd["kind"][:t])
            stg["best_w"].index_copy_(0, trd, wbd["bw"][:t])
            stg["margin"].index_copy_(0, trd, wbd["mg"][:t])
            stg["dec"].index_copy_(0, trd, wbd["dec"][:t])
        outs["decoding"][c0:c0 + Bc].copy_(stg["dec"][:Bc])      # step 4: the group-level row region
        outs["feasible"][c0:c0 + Bc].copy_(stg["feasible"][:Bc])
        outs["weight"][c0:c0 + Bc].copy_(stg["best_w"][:Bc])
        outs["best_kind"][c0:c0 + Bc].copy_(stg["best_kind"][:Bc])
        outs["rank"][c0:c0 + Bc].copy_(stg["rank"][:Bc])
        outs["k_np"][c0:c0 + Bc].copy_(stg["k_np"][:Bc])
        outs["margin"][c0:c0 + Bc].copy_(stg["margin"][:Bc])


def sector_shapes_42(d) -> tuple[list, list, list[dict]]:
    """data.npz (or a dict with the same keys) -> the 42 subproblems' matrices/priors/kinds (mirroring gpu_soft.GpuSoftFilter's
    constructor L20-39: M_same = vstack(H,A) shared by same + the 10 augs; M_f[i] = vstack(H,A_i)
    for forced_i; index = s*21 + t: t=0 same, t=1..10 aug_{t-1}, t=11..20 forced_{t-11})."""
    shapes, priors, kinds = [], [], []

    def one(sector: str):
        H = sp.csr_matrix(d[f"{sector}_H"].item())
        A = sp.csr_matrix(d[f"{sector}_A"].item())
        pr = np.asarray(d[f"{sector}_priors"], dtype=np.float64)
        k = A.shape[0]
        Ms = sp.vstack((H, A), format="csr", dtype=np.uint8)
        Mf = [sp.vstack((H, A.getrow(i)), format="csr", dtype=np.uint8)
              for i in range(k)]
        shapes.append(Ms); priors.append(pr)
        kinds.append({"sector": sector, "t": 0, "kind": KIND_SAME, "i": None})
        for i in range(k):                                   # the augs share M_same
            shapes.append(Ms); priors.append(pr)
            kinds.append({"sector": sector, "t": 1 + i, "kind": KIND_AUG, "i": i})
        for i in range(k):
            shapes.append(Mf[i]); priors.append(pr)
            kinds.append({"sector": sector, "t": 11 + i, "kind": KIND_FORCED, "i": i})

    one("s0")
    one("s1")
    k0 = sp.csr_matrix(d["s0_A"].item()).shape[0]
    assert len(shapes) == 2 * (1 + 2 * k0)                    # real data k=10 -> 42
    return shapes, priors, kinds


# ------------------------------------------------------------------ #
# numpy semantic oracle: an independent implementation of the vendor OSD-CS semantics.           #
# A bitwise gate for tie-free llr: a uniquely determined column order must match this oracle.     #
# ------------------------------------------------------------------ #
