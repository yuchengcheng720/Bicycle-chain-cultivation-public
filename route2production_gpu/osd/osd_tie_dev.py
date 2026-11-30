# -*- coding: utf-8 -*-
"""OSD tie refinement on device (`_TIE_DEV`, always on in production; there is no host refinement arm).

Replaces `_async_finalize`'s host refinement/rebuild/write-back segment (osd_gpu.py `_tie_refine_host`'s
line-by-line python loops + 5 pinned H2D + 4 index_copy_) wholesale with one out-of-graph eager Triton
kernel `_tie_refine_dev_kernel` writing the `P["async_stage"][slot]` row region directly; under TIE_DEV
`_async_prefetch` keeps only the E_j flag read + the cdev count D2H (the overflow check); every other
D2H / ci assembly / T gather is skipped. The kernel is **stream-ordered on the main stream** (after
`replay(j)`, before `replay(j+1)` -- carried by the prefetch(i=j+1) phase), reading pool data with no new sync structure (the same argument as the live write-back).

Semantic contract (design doc section 2, itemized against `_tie_refine_host` osd_gpu.py:2399-2457):
  1. f64 **strict column-order left fold** (np.cumsum semantics): in-kernel = an ascending-word scan of
     the Px bitset (in-word LSB-first = column ascending = vendor order) + a **zero-skipping f64 fold**
     (only set columns are added). Zero-skip addition-equivalence theorem: w_full = log(1/p) is all
     ≥ +0.0 and partial sums stay ≥ +0.0; under IEEE-754 RN, x + +0.0 = x (x ≥ +0.0) and +0.0 + w = w
     (w ≥ 0) are both exact → skipping Px=0 columns matches numpy's zero-laden cumsum bitwise in the final bits.
  2. The segment's **first minimum** (argmin first-come-first-served): candidate order k = 0 (osd0) →
     1..nt (single-flip π order) → nt+1..nt+np (pairs ascending in p; i outer, j inner, guaranteed by
     the cidx_pp pair order); replace only on strict `acc < v1` → the first minimum wins.
  3. margin = the smallest in-segment value >bw − bw, **one f64 subtraction**; an empty segment (v2
     unset) gives 0.0. A single scan tracks (v1, win, v2, has2); v2's update order = "acc<v1 →
     v2←old v1" (the old v1 is strictly greater than the new v1, enters the set) / "acc>v1 →
     v2←min(v2, acc)" / equal → untouched (the =bw value never enters) → the final value =
     min{exact[k]: exact[k] > bw}, equal to np.sort(exact[exact>bw])[0].
  4. A candidate's Px bitset = the x0 word pack (the x0 bits of pivot columns) + the pivot-region flip
     (R_k = the T column-bit row XOR the x0 bits) + extra column sets (single-flip cidx_sf / the pair
     cidx_pp's two columns); under Px[:, pc] assignment semantics the flip equals XOR (x0[pc[r]] ≡ xb[r]
     by construction), and the trailing extra-column |= True matches the host's scatter order.
  5. The dec bit pattern ≡ the winning candidate's Px (pivot region = xb⊕R_win, col1/col2 set, the
     rest 0; the host's dec[pc]=x0p[pr] → dec[col1]|= → dec[col2]|= end state is bitwise-identical to
     Px[win]) → in-kernel, the winner's word pack is scatter-written into the stg["dec"] row in 64-bit slices (unique locations, no atomics).
  6. No Kahan/tree/pairwise reductions (not bitwise-equal); a pure addition chain with no multiplication
     and no FMA contraction surface; w_full goes through the pool buffer P["wfull"] H2D bit-faithfully (= sh.w_full_np = np.log(1/priors)).

All inputs are device-resident: the cdev pool buffers (n_tt/n_pp/tt_off/pp_off/tt_pos/cidx_sf/pp_pos/
cidx_pp, the three-kernel in-graph products) + the pooled T/used/piv_col/x0_rows + the new P["wfull"].
A pathological overflow (cdev cap 32768, the same check as osd_gpu) → the whole chunk falls back to the live
host full path (prefetch/finalize both take the host path; the pool data has not yet been overwritten
by replay(i) at that moment → fallback correctness unchanged; counted in osd_gpu._TIE_DEV_FALLBACKS).

Kernel shape: one CTA per tie row (grid=(t,)); a serial k
loop over the row's candidates (measured K = 1+nt+np ≈ 2.1/row, ncand 278.8/tie 246.6); per candidate:
  · the 88-word x0 base → the candidate word pack cs (global scratch, one row per CTA, L1-hot);
  · the pivot-region flip = R_k bits computed on the (M=512,) row vector, scattered per word (each
    word = an OR of hit bits, tl.sum integer-exact; word positions unique);
  · the fold = ascending words + an in-word ctz chain extracting the lowest set bit (= column
    ascending); acc is a dependent f64 addition chain (w_full's 44.7KB stays in L1/L2; chain ≤ rank+2 ≈ 470);
  · the (v1, win, v2, has2) scalar sequential update (see 3.);
The winner's word pack is copied to ws at the win-update moment (no second rebuild).

CPU unit-testable: TRITON_INTERPRET=1 runs this kernel vs `_tie_refine_host` over the five fields
(kinds/tids/bws/mgs/dec_rows) bitwise.
"""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from route2production_gpu.config import defaults as D

@triton.jit
def _td_ctz64(lb):
    """ctz of a nonzero power-of-two i64 scalar (halving scan; no libdevice dependency, pure scalar)."""
    p = 0
    x = lb
    if (x & 0xFFFFFFFF) == 0:
        p += 32
        x = x >> 32
    if (x & 0xFFFF) == 0:
        p += 16
        x = x >> 16
    if (x & 0xFF) == 0:
        p += 8
        x = x >> 8
    if (x & 0xF) == 0:
        p += 4
        x = x >> 4
    if (x & 0x3) == 0:
        p += 2
        x = x >> 2
    if (x & 0x1) == 0:
        p += 1
    return p

@triton.jit(do_not_specialize=["m", "n", "rw", "NW", "stT"])
def _tie_refine_dev_kernel(
    tr_ptr,            # (t,) i32 tie-row global row numbers (chunk-pool coordinates)
    ntt_ptr, ttoff_ptr, npp_ptr, ppoff_ptr,     # cdev (B,) i32
    ttpos_ptr, cidxs_ptr, pppos_ptr, cidxp_ptr,  # cdev lists i32
    T_ptr,             # (B, n, rw) i64 column-bit packs
    used_ptr, piv_ptr, x0_ptr,                   # (B, m) i8/i64/i8
    wfull_ptr,         # (n,) f64 per-column weights (the pool P["wfull"])
    zero_ptr,          # (1,) f64 constant zero (the bit-exact source for f64 scalar init)
    xs_ptr, cs_ptr, ws_ptr,                      # scratch (tmax, NW) i64
    kout_ptr, tout_ptr, bwout_ptr, mgout_ptr,    # (t,) per-row outputs (debug)
    dk_ptr, dw_ptr, dm_ptr, ddec_ptr,            # stg:best_kind/best_w/margin/dec
    m, n, rw, NW, stT,
    M: tl.constexpr,
):
    """One CTA per tie row; the semantic contract is in the module header. Every output bit is unique
        (row/word/candidate mutually exclusive) → no atomics, bitwise deterministic."""
    pid = tl.program_id(0).to(tl.int64)
    b = tl.load(tr_ptr + pid).to(tl.int64)     # the global row
    nt = tl.load(ntt_ptr + b)                  # i32: single-flip candidate count (π order)
    toff = tl.load(ttoff_ptr + b)
    npr = tl.load(npp_ptr + b)                 # i32: pair candidate count
    poff = tl.load(ppoff_ptr + b)
    K = 1 + nt + npr                           # candidate order [osd0][single-flip][pairs]

    offs = tl.arange(0, M)                     # the row window (m ≤ 512)
    rm = offs < m
    usd = tl.load(used_ptr + b * m + offs, mask=rm, other=0) != 0
    pv = tl.load(piv_ptr + b * m + offs, mask=rm & usd, other=0)
    xb = tl.load(x0_ptr + b * m + offs, mask=rm & usd, other=0) != 0
    wv = pv // 64                              # pivot column → word number
    sh = pv % 64                               # pivot column → in-word bit
    xb64 = xb.to(tl.int64)
    onev = tl.full((M,), 1, tl.int64)          # the 1 used to set in-word bits (i64)
    on = tl.where(rm & usd, xb64 << sh, tl.zeros((M,), dtype=tl.int64))
    # ---- the x0 base word pack (88 words; each word = the disjoint OR of that word's pivot bits = an integer sum) ----
    for w in range(NW):
        sel = rm & usd & (wv == w)
        word = tl.sum(tl.where(sel, on, tl.zeros((M,), dtype=tl.int64)), 0)
        tl.store(xs_ptr + pid * NW + w, word)
    # the f64 scalar initial values come from the constant-zero buffer (bit-exact +0.0; rules out the
    # f32 type ambiguity of python float literals → the whole fold chain stays f64)
    z64 = tl.load(zero_ptr)
    oneS = tl.min(onev, 0)                     # the scalar i64 1
    v1 = z64
    v2 = z64
    win = -1
    has2 = 0
    for k in range(K):                         # candidates in series (see the module header)
        # Loop-head barrier (added after the nw=2 check failed twice): between the previous round's
        # fold's cs reads and this round's cs-copy writes lies a cross-warp WAR (the writing warp going
        # first would let a reading warp tear into a mixed old/new word pack); ws's win-update WAW at the
        # same point is protected too. Executed unconditionally; all threads arrive together.
        tl.debug_barrier()
        # ---- Px_k = x0-base copy + pivot-region flip + extra columns ----
        for w in range(NW):
            tl.store(cs_ptr + pid * NW + w,
                     tl.load(xs_ptr + pid * NW + w))
        # Cross-warp write-then-read barrier. The xs→cs word-pack copy is an (M,) vector store
        # (elements sliced by warp; with multiple warps two warps write it), and the following flip/
        # extra-column RMW loads and the fold loads are scalar whole-word reads -- without a barrier,
        # interleaved writing/reading warps read partially stale words (production _TD_WARPS=1, single
        # warp, never triggers; the nw=2 gate reproduces the nondeterministic tie-winner flips, i.e.
        # this defect class). The four barrier positions (after the td load; before the three dependent loads below);
        # under nw=1 a barrier is vacuous for a single warp and the output stays byte-identical (checked).
        tl.debug_barrier()
        if k >= 1:
            if k <= nt:                        # ---- single flip k-1 (π order) ----
                col = tl.load(cidxs_ptr + (toff + k - 1).to(tl.int64)
                              ).to(tl.int64)
                tw = tl.load(T_ptr + (b * stT + col * rw) + offs // 64,
                             mask=rm & usd, other=0)
                R = ((tw >> (offs % 64)) & 1) != 0
                bitf = tl.where(rm & usd & R, onev << sh,
                                tl.zeros((M,), dtype=tl.int64))
                for w in range(NW):
                    sel = rm & usd & R & (wv == w)
                    fw = tl.sum(tl.where(sel, bitf,
                                         tl.zeros((M,),
                                                  dtype=tl.int64)), 0)
                    if fw != 0:
                        tl.debug_barrier()     # sync before the RMW read (fw is a CTA scalar, the branch is uniform, barrier-safe)
                        cur = tl.load(cs_ptr + pid * NW + w)
                        tl.store(cs_ptr + pid * NW + w, cur ^ fw)
                tl.debug_barrier()             # after the word-flip RMW writes, before the extra-column RMW read
                cur = tl.load(cs_ptr + pid * NW + (col // 64))
                tl.store(cs_ptr + pid * NW + (col // 64),
                         cur | (oneS << (col % 64)))
            else:                              # ---- pair k-1-nt (ascending p) ----
                e2 = 2 * (poff + (k - 1 - nt))
                ci = tl.load(cidxp_ptr + e2.to(tl.int64)).to(tl.int64)
                cj = tl.load(cidxp_ptr + (e2 + 1).to(tl.int64)).to(tl.int64)
                twi = tl.load(T_ptr + (b * stT + ci * rw) + offs // 64,
                              mask=rm & usd, other=0)
                twj = tl.load(T_ptr + (b * stT + cj * rw) + offs // 64,
                              mask=rm & usd, other=0)
                R = (((twi >> (offs % 64)) ^ (twj >> (offs % 64)))
                     & 1) != 0
                bitf = tl.where(rm & usd & R, onev << sh,
                                tl.zeros((M,), dtype=tl.int64))
                for w in range(NW):
                    sel = rm & usd & R & (wv == w)
                    fw = tl.sum(tl.where(sel, bitf,
                                         tl.zeros((M,),
                                                  dtype=tl.int64)), 0)
                    if fw != 0:
                        tl.debug_barrier()     # before the pair-branch word-flip RMW read (same position as the single-flip branch; fw is a uniform scalar)
                        cur = tl.load(cs_ptr + pid * NW + w)
                        tl.store(cs_ptr + pid * NW + w, cur ^ fw)
                # the two extra columns (foc[iu[p]] first, foc[ju[p]] second; |= True semantics)
                tl.debug_barrier()             # after the flip RMW writes, before the extra-column RMW read
                cur = tl.load(cs_ptr + pid * NW + (ci // 64))
                tl.store(cs_ptr + pid * NW + (ci // 64),
                         cur | (oneS << (ci % 64)))
                # The ci store
                # →cj load is a cross-warp RAW without a barrier -- when ci//64 == cj//64 (same word)
                # the cj RMW reads the old value and drops the ci bit → that candidate's weight/winner/
                # margin can go wrong; the :223 barrier does not cover this pair. nw=1's single warp is
                # program-order immune, and the barrier is vacuous at zero cost; once per tie pair candidate (K≈2.1/row, µs scale).
                tl.debug_barrier()
                cur = tl.load(cs_ptr + pid * NW + (cj // 64))
                tl.store(cs_ptr + pid * NW + (cj // 64),
                         cur | (oneS << (cj % 64)))
        # Loop-tail barrier (added after the nw=2 check failed twice): last-word RMW store → fold
        # load is a cross-warp RAW (when the last word hits, no reduction point follows as a backstop);
        # the fold reads whole words, and reading before the writing warp arrives = a torn word pack → wrong fold value / wrong winner. Executed unconditionally.
        tl.debug_barrier()
        # ---- the fold: ascending words + in-word LSB-first (= column ascending = vendor order), zero-skip ----
        acc = tl.load(zero_ptr)
        for w in range(NW):
            word = tl.load(cs_ptr + pid * NW + w)
            while word != 0:
                lb = word & (-word)            # the lowest set bit (a power of two)
                p = _td_ctz64(lb)
                acc = acc + tl.load(wfull_ptr + (64 * w + p).to(tl.int64))
                word = word ^ lb
        # ---- the segment's first-minimum/second-minimum (sequential; k ascending = candidate order; see contract 2/3) ----
        if k == 0:
            v1 = acc
            win = 0
            for w in range(NW):                # the winner's word pack (osd0)
                tl.store(ws_ptr + pid * NW + w,
                         tl.load(cs_ptr + pid * NW + w))
        elif acc < v1:
            v2 = v1
            has2 = 1
            v1 = acc
            win = k
            for w in range(NW):
                tl.store(ws_ptr + pid * NW + w,
                         tl.load(cs_ptr + pid * NW + w))
        elif acc > v1:
            if has2 == 0:
                v2 = acc
                has2 = 1
            elif acc < v2:
                v2 = acc
    # ---- the five output fields + direct stg writes ----
    if win == 0:
        kind = 0
    elif win <= nt:
        kind = 1
    else:
        kind = 2
    kind = kind.to(tl.int64)
    if kind == 1:
        tid = tl.load(ttpos_ptr + (toff + win - 1).to(tl.int64))
    elif kind == 2:
        tid = tl.load(pppos_ptr + (poff + win - 1 - nt).to(tl.int64))
    else:
        tid = 0
    tid = tid.to(tl.int64)
    mg = v2 - v1
    if has2 == 0:
        mg = tl.load(zero_ptr)
    tl.store(kout_ptr + pid, kind)
    tl.store(tout_ptr + pid, tid)
    tl.store(bwout_ptr + pid, v1)
    tl.store(mgout_ptr + pid, mg)
    tl.store(dk_ptr + b, kind)                 # the stg row region (unique location)
    tl.store(dw_ptr + b, v1)
    tl.store(dm_ptr + b, mg)
    tl.debug_barrier()                         # after the winner-pack ws writes, before the dec scatter reads (when the last candidate wins, no reduction point follows as a backstop)
    ss = tl.arange(0, 64)
    for w in range(NW):                        # dec = the winner's word pack → n bool
        word = tl.load(ws_ptr + pid * NW + w)
        bits = ((word >> ss) & 1).to(tl.int8)
        cm = (64 * w + ss) < n
        tl.store(ddec_ptr + b * n + (64 * w + ss), bits, mask=cm)

_TD_M = 512                                        # the row-window constexpr (m ≤ 512)
# num_warps=1 (avoids the multi-warp defect described below, including an intermittent illegal access):
# Triton 3.8.0 has a scheduling-dependent nondeterministic execution defect for this kernel shape
# (i64 word packs + a scalar while/ctz chain + M=512 vectors + cross-warp tl.sum reductions) under
# multiple warps -- the same input flips tie winners randomly across processes/timings (measured on
# the decode_seam 512 corpus: with nw=2, 3/5 processes flipped 1-4 rows, occasionally degrading to
# an illegal access = 4 crashes in 14 runs; with nw=1, 0/2 flips and
# bitwise-identical to the host refinement arm). Evidence chain: a coredump
# (CUDA_ENABLE_COREDUMP_ON_EXCEPTION) identified the faulting grid as this kernel (the .cudbg.param
# tail scalars m/n/rw/NW/stT match exactly) with all 26 argument pointers valid; LB/memcheck/cuda-gdb
# serialization all hid the fault ⇒ scheduling-dependent ⇒ a cross-warp barrier/reduction interleaving
# defect, not an algorithm/input-domain error (an instrumented kernel copy showed 0/8 index-domain
# violation classes, also on record). nw=1 = single warp: tl.sum degrades to in-warp shuffles, no
# cross-warp barriers -- this defect class disappears structurally. Bitwise equivalence: num_warps only
# changes the addition tree of the (M,) integer reduction (hit bits disjoint → the integer sum is exact,
# tree-shape irrelevant); the f64 fold is a scalar serial chain, warp-count independent → the output is
# bitwise-unchanged (checked). Cost: kernel time rises slightly (M=512 goes from 64 threads to 32 threads ×2 elements/thread), µs scale, far below the millisecond chunk replays; the bulk of the TD win is the host-side refinement going offline, unaffected.
_TD_WARPS = D.OSD_TD_WARPS
# The constant D.OSD_TD_WARPS=1 (the zero-env value; the nw=2 diagnostic arm does not ship).
# Standing declaration: the 9 barriers cover the **located** set of cross-warp RAWs
# (the ci→cj pair included), but full semantic completeness at nw≥2 is
# **unproven** -- a ten-replay/4-sample run saw 1 inter-run mismatch (vs the always-bitwise
# reference; low-frequency intermittent), a residual scheduling race. **nw≥2 is diagnostic/
# hardening use only; no completeness claim**; production _TD_WARPS=1 is single-warp program-order immune, zero exposure.


def td_nwords(n: int) -> int:
    """Word count of the column bitset (ceil(n/64); n=5590 → 88)."""
    return (int(n) + 63) // 64


def tie_dev_set_wfull(P, sh) -> None:
    """Pool buffer P["wfull"] (n,) f64 lazy build + per-shape refresh (= sh.w_full_np =
    np.log(1/priors), H2D bit-faithful; call site = _async_run_chunks' per-shape constant-refresh
    block, stream-ordered before that chunk's replay and after the previous chunk's refinement kernel → the constant is race-free)."""
    n = int(sh.n)
    dev = P["llr"].device
    wf = P.get("wfull")
    if wf is None or int(wf.shape[0]) != n or wf.device != dev:
        wf = torch.empty(n, dtype=torch.float64, device=dev)
        P["wfull"] = wf
    wt = getattr(sh, "w_full_t", None)
    if wt is None or wt.device != dev or int(wt.shape[0]) != n:
        wt = torch.as_tensor(np.ascontiguousarray(sh.w_full_np),
                             dtype=torch.float64, device=dev)
        sh.w_full_t = wt
    if P.get("wfull_shape") != sh.key:
        wf.copy_(wt)
        P["wfull_shape"] = sh.key


def tie_dev_pool(P) -> dict:
    """The TIE_DEV kernel's scratch assets (resident pool, lazy): xs/cs/ws (bmax, NW) i64 word-pack
    scratch (rows mutually exclusive across CTAs, indexed by pid); the tr/trpin tie-row upload pair;
    four per-row small outputs (kinds/tids/bws/mgs, debug only; production writes the row region into stg directly); the zero constant-zero f64."""
    td = P.get("tiedev")
    if td is not None:
        return td
    dev = P["llr"].device
    n = int(P["geo"][3])
    B = int(P["bmax"])
    NW = td_nwords(n)
    td = {
        "NW": NW,
        "xs": torch.empty(B, NW, dtype=torch.int64, device=dev),
        "cs": torch.empty(B, NW, dtype=torch.int64, device=dev),
        "ws": torch.empty(B, NW, dtype=torch.int64, device=dev),
        "tr": torch.empty(B, dtype=torch.int32, device=dev),
        "trpin": torch.empty(B, dtype=torch.int32, pin_memory=True),
        "kout": torch.empty(B, dtype=torch.int64, device=dev),
        "tout": torch.empty(B, dtype=torch.int64, device=dev),
        "bwout": torch.empty(B, dtype=torch.float64, device=dev),
        "mgout": torch.empty(B, dtype=torch.float64, device=dev),
        "zero": torch.zeros(1, dtype=torch.float64, device=dev),
    }
    P["tiedev"] = td
    return td


def tie_dev_prefetch_launch(p, B, sh, P, rec, tie_rows, t, ev) -> bool:
    """The TIE_DEV prefetch phase: count D2H + overflow check → tr upload → kernel launch (main
    stream, stream-ordered after replay(j) and before replay(j+1); the caller guarantees this function
    is called inside the prefetch(i=j+1) body, before replay(i) is dispatched). Returns True = launched
    (p["tiedev"]=True, finalize takes the kernel arm); False = overflow fallback (the caller falls
    through to the live cdev/gather path; this chunk's prefetch/finalize both take the host path; counted in osd_gpu._TIE_DEV_FALLBACKS)."""
    from route2production_gpu.osd import osd_gpu as OG   # the same module instance (counters/utilities)
    cdv = P["cdev"]
    pslot = None
    cdh = OG._cand_dev_pin(P, pslot)
    cdh["n_tt"][:B].copy_(cdv["n_tt"][:B], non_blocking=True)
    cdh["n_pp"][:B].copy_(cdv["n_pp"][:B], non_blocking=True)
    ev.record(torch.cuda.current_stream())
    ev.synchronize()                                # the stream residue = write-backs (millisecond scale)
    n_tt_all = cdh["n_tt"][:B].numpy()
    n_pp_all = cdh["n_pp"][:B].numpy()
    if OG._cand_dev_overflows(n_tt_all, n_pp_all, cdv["cap"]):
        OG._TIE_DEV_FALLBACKS += 1
        OG.log("osd_tie_dev: cdev lists overflow the bucket; this chunk falls back to the live host full path"
               "(counted in _TIE_DEV_FALLBACKS)")
        return False
    td = tie_dev_pool(P)
    if "wfull" not in P:                            # normally already placed by the constant-refresh block;
        tie_dev_set_wfull(P, sh)                    # backstop (early pool-reuse path)
    trnp = np.asarray(tie_rows, dtype=np.int32)
    td["trpin"][:t].copy_(torch.from_numpy(trnp))
    td["tr"][:t].copy_(td["trpin"][:t], non_blocking=True)
    st = rec["state"]
    stg = P["async_stage"][p["slot"]]
    m, n, rw = int(sh.m), int(sh.n), int(sh.rw)
    NW = td["NW"]
    _tie_refine_dev_kernel[(t,)](
        td["tr"], cdv["n_tt"], cdv["tt_off"], cdv["n_pp"], cdv["pp_off"],
        cdv["tt_pos"], cdv["cidx_sf"], cdv["pp_pos"], cdv["cidx_pp"],
        st["T"], st["used"].view(torch.int8), st["piv_col"],
        st["x0_rows"].view(torch.int8),
        P["wfull"], td["zero"],
        td["xs"], td["cs"], td["ws"],
        td["kout"], td["tout"], td["bwout"], td["mgout"],
        stg["best_kind"], stg["best_w"], stg["margin"],
        stg["dec"].view(torch.int8),
        m, n, rw, NW, n * rw,
        M=_TD_M, num_warps=_TD_WARPS)
    OG._TIE_DEV_LAUNCHES += 1
    p["tiedev"] = True
    return True




_WARM_CACHE: dict = {}


def tie_dev_warmup(dev) -> None:
    """JIT warm-up (called during pool pre-build): an all-zero dummy input of minimal size (K=1, the
    osd0 path) launches each form once (the tr-row-number form, the only form, so production's first launch waits on zero compilation). constexpr/argument
    dtypes fully match the production launches → compile-cache hits. The dummy assets are cached per device (module level), outside the pool."""
    key = (str(dev), torch.cuda.current_device() if dev.type == "cuda" else -1)
    dummy = _WARM_CACHE.get(key)
    # Constants hoisted: B/n/m/rw/NW used to be defined inside the miss
    # branch; once the cache hit, a second warmup call (once at pool pre-build, once
    # at backend init) hit UnboundLocalError -- hoisted to function level, zero semantic change.
    n, m, rw, B = 64, 8, 1, 1
    NW = td_nwords(n)
    if dummy is None:
        z8 = lambda *a: torch.zeros(*a, dtype=torch.int8, device=dev)   # noqa: E731
        dummy = {
            "tr": torch.zeros(B, dtype=torch.int32, device=dev),
            "n_tt": torch.zeros(B, dtype=torch.int32, device=dev),
            "tt_off": torch.zeros(B, dtype=torch.int32, device=dev),
            "n_pp": torch.zeros(B, dtype=torch.int32, device=dev),
            "pp_off": torch.zeros(B, dtype=torch.int32, device=dev),
            "tt_pos": torch.zeros(4, dtype=torch.int32, device=dev),
            "cidx_sf": torch.zeros(4, dtype=torch.int32, device=dev),
            "pp_pos": torch.zeros(4, dtype=torch.int32, device=dev),
            "cidx_pp": torch.zeros(8, dtype=torch.int32, device=dev),
            "T": torch.zeros(B, n, rw, dtype=torch.int64, device=dev),
            "used": z8(B, m), "x0": z8(B, m),
            "piv": torch.zeros(B, m, dtype=torch.int64, device=dev),
            "wfull": torch.zeros(n, dtype=torch.float64, device=dev),
            "zero": torch.zeros(1, dtype=torch.float64, device=dev),
            "xs": torch.zeros(B, NW, dtype=torch.int64, device=dev),
            "cs": torch.zeros(B, NW, dtype=torch.int64, device=dev),
            "ws": torch.zeros(B, NW, dtype=torch.int64, device=dev),
            "kout": torch.zeros(B, dtype=torch.int64, device=dev),
            "tout": torch.zeros(B, dtype=torch.int64, device=dev),
            "bwout": torch.zeros(B, dtype=torch.float64, device=dev),
            "mgout": torch.zeros(B, dtype=torch.float64, device=dev),
            "dk": torch.zeros(B, dtype=torch.int64, device=dev),
            "dw": torch.zeros(B, dtype=torch.float64, device=dev),
            "dm": torch.zeros(B, dtype=torch.float64, device=dev),
            "ddec": z8(B, n),
        }
        _WARM_CACHE[key] = dummy
    _tie_refine_dev_kernel[(1,)](
        dummy["tr"], dummy["n_tt"], dummy["tt_off"], dummy["n_pp"],
        dummy["pp_off"], dummy["tt_pos"], dummy["cidx_sf"], dummy["pp_pos"],
        dummy["cidx_pp"], dummy["T"], dummy["used"], dummy["piv"],
        dummy["x0"], dummy["wfull"], dummy["zero"],
        dummy["xs"], dummy["cs"], dummy["ws"],
        dummy["kout"], dummy["tout"], dummy["bwout"], dummy["mgout"],
        dummy["dk"], dummy["dw"], dummy["dm"], dummy["ddec"],
        8, 64, 1, td_nwords(64), 64 * 1,
        M=_TD_M, num_warps=_TD_WARPS)
