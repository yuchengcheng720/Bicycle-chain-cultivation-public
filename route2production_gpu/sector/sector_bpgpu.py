# -*- coding: utf-8 -*-
# The BP semantics of this file replicate, operation by operation, bp_decode_parallel of ldpc 2.4.1
# (src_cpp/bp.hpp; https://github.com/quantumgizmos/ldpc, MIT, Copyright (c) 2024 Joschka Roffe;
# see THIRD_PARTY_LICENSES/LICENSE.ldpc).
# The Triton min-sum kernels of this file (_bp_check_kernel, _bp_bit_vendor_kernel and their
# merged-launch versions _bp_check_kernel_g, _bp_bit_vendor_kernel_g) are derived from tridec
# (https://github.com/bledden/tridec), Copyright (c) the tridec authors (Blake Ledden), licensed
# under the Apache License, Version 2.0; see THIRD_PARTY_LICENSES/LICENSE.tridec. Source: the
# patched snapshot preceding tridec 0.2.2 named in relay/tables/edge_tables.py; paths relative
# to its tridec/ package:
#   backends/relay_triton.py:87-145  _check_update_kernel (two-minimum / sign-parity
#                                    exclude-self min-sum with the dynamic-degree loop)
#   backends/bp_triton.py:143-186    _bit_update_kernel (edge-gather loop structure)
# Modified: the check kernel counts a zero variable-to-check message as negative (mu <= 0 in the
# sign parity, own sign +1 only for mu > 0) to follow ldpc's bp.hpp; the bit kernel replaces the
# "posterior minus own message" update by a forward prefix sweep and a reverse suffix sweep in
# ldpc's summation order; the merged-launch versions add a third grid dimension that shifts the
# table and state addressing per group. The device parity kernel _bp_parity_kernel and all host
# code are not derived from tridec.
"""Soft screen (sector soft-filter) BP section moved to GPU: Triton two-kernel batched min-sum,
42 subproblems/shot (route2production_gpu single route;
the production subset of the authors' GPU development code).

The subproblems are the sector sub-problems of the CPU soft-output filter
(decoder_soft_output_filter/soft_output_decoder.py, _sector_scores). Each shot, each sector has
21 subproblems: 1 same + k=10 aug (sharing M_same=vstack(H,A)) + 10 forced (each with M_f[i]=vstack(H,A_i)), 42 over both sectors:
    same: [syn|bits]; aug_i: [syn|bits XOR e_i]; forced_i: [syn|1-bits_i].

[BP semantics = an op-by-op replication of ldpc 2.4.1 bp.hpp bp_decode_parallel] (ms_scaling_factor=1.0,
max_iter=10):
  check side: total_sgn = s_c + Σ_e[b2c_e<=0]; magnitude = min of the forward prefix-min and the
    reverse suffix-min (= the exclude-self minimum, numerically identical to the two-minimum scan, ties included); c2b = ±ms·excl_min.
  bit side: forward column sweep (rows ascending) b2c_e = lam+Σ_before, posterior = lam+Σc2b (in-order sums);
    [hidden reverse column re-sweep] (rows descending) b2c_e += Σ_after → b2c = prefix+suffix (a symmetric
    exteriorization; its two-pass association order ≠ (lam+col_tot)−c2b). Hard decision posterior<=0; convergence = M·dec ≡ s;
    per-iteration early stop (returns on first convergence).

The only schedule is lockstep (all 21 groups of a wave advance in lockstep, one .cpu() sync per
iteration batch-checks convergence, first-convergence capture = the vendor's per-iteration early stop);
the 10 forced groups launch merged (the merged forced launch, 2 kernels per iteration); parity goes through the device
parity kernel. Table source = relay.tables.edge_tables.RelayTables (pure numpy; table bytes pinned by
tests/test_decode_tables.py).

Not included in this package: a forced-merge switch and a per-group launch
path, a skip of the subproblems of un-converged shots, narrow BP message storage (int8/fp16),
a host parity chain, a fixed-10-iteration schedule, torch mirror kernels and a CPU
path, comparison references, self-checks/smoke/timing/CLI, and sys.path injection.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp
import torch
import triton
import triton.language as tl

from route2production_gpu.relay.tables.edge_tables import RelayTables

INF = 1.0e30
MAX_ITER = 10
VARIANTS = ("lockstep",)
DTYPES = ("float32", "float64")
TORCH_DT = {"float32": torch.float32, "float64": torch.float64}
TL_DT = {"float32": tl.float32, "float64": tl.float64}
DEFAULT_WAVE = {"float32": 256, "float64": 128}   # shots per lockstep wave (VRAM)
STATUS_ZERO, STATUS_CONV, STATUS_FAIL = 0, 1, 2

# ---- Device parity check of the bp lockstep loop ------------------------------- #
# A single-launch Triton parity kernel (integer XOR; the argument for its equality with an integer
# scatter-add parity is in the _bp_parity_kernel docstring).
PARITY_KVEC = 64                  # edge-loop vectorization width (parameter scan k16-64 flat; 64 taken)
PARITY_BLOCK_S = 128              # row block (parameter scan b64-256 flat)
PARITY_WARPS = 4                  # parameter scan w4/w8 flat; 4 taken


# --------------------------------------------------------------------- #
# Hand-written Triton kernels (semantics = an op-by-op replication of bp.hpp)     #
# --------------------------------------------------------------------- #
@triton.jit
def _bp_check_kernel(MU_ptr, NU_ptr, SSIGN_ptr, CEDGE_ptr, DEG_ptr,
                     S, E, C, ms,
                     MAXDEG_C: tl.constexpr, BLOCK_S: tl.constexpr,
                     INF_: tl.constexpr, DT: tl.constexpr):
    """Exclude-self min-sum for one check: two-minimum scan (numerically ≡ vendor prefix/suffix-min)
    + sign parity (b2c<=0 counts as negative; sgn = s_c+Σ_all+own ≡ s_c+Σ_others mod 2).
    Message storage = the compute dtype."""
    pid_s = tl.program_id(0)
    c = tl.program_id(1)
    s_off = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_off < S
    neg_par = tl.zeros((BLOCK_S,), dtype=tl.int32)
    min1 = tl.full((BLOCK_S,), INF_, dtype=DT)
    min2 = tl.full((BLOCK_S,), INF_, dtype=DT)
    deg_c = tl.load(DEG_ptr + c)                       # scalar loop bound
    for k in range(deg_c):
        e = tl.load(CEDGE_ptr + c * MAXDEG_C + k)
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        mu = tl.load(MU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        a = tl.abs(mu)
        a = tl.where(real, a, INF_)
        isneg = (mu <= 0.0) & real                      # vendor: <=0 counts as negative
        neg_par = neg_par ^ isneg.to(tl.int32)
        new_min1 = tl.minimum(min1, a)
        a_lt_min1 = a < min1
        min2 = tl.where(a_lt_min1, min1, tl.minimum(min2, a))
        min1 = new_min1
    ssign = tl.load(SSIGN_ptr + c * S + s_off, mask=s_mask, other=1.0)
    check_sign = tl.where(neg_par == 0, 1.0, -1.0)
    for k in range(deg_c):
        e = tl.load(CEDGE_ptr + c * MAXDEG_C + k)
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        mu = tl.load(MU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        a = tl.abs(mu)
        self_sign = tl.where(mu > 0.0, 1.0, -1.0)       # b2c==0 → counted as negative
        sign_others = check_sign * self_sign
        is_min1 = a == min1
        min_others = tl.where(is_min1, min2, min1)
        min_others = tl.where(min_others >= INF_, 0.0, min_others)
        nu = ms * ssign * sign_others * min_others
        tl.store(NU_ptr + e_safe * S + s_off, nu, mask=s_mask & real)


@triton.jit
def _bp_bit_vendor_kernel(NU_ptr, MU_ptr, POST_ptr, LAM_ptr, BEDGE_ptr,
                          S, E, N,
                          MAXDEG_B: tl.constexpr, MAXDEG_B_PAD: tl.constexpr,
                          BLOCK_S: tl.constexpr,
                          DT: tl.constexpr):
    """The vendor's two-pass update for one bit (bp.hpp L242-262 + L313-318, same op order):
    forward (rows ascending) registers each edge's prefix; b2c_e = lam+Σ_before; posterior = lam+Σc2b;
    the reverse re-sweep (rows descending) sets b2c_e = prefix + Σ_after (pad lanes add exactly 0.0).
    MAXDEG_B_PAD = next_pow2(MAXDEG_B) (tl.arange needs a power of two; extra lanes never match)."""
    pid_s = tl.program_id(0)
    b = tl.program_id(1)
    s_off = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_off < S
    lam = tl.load(LAM_ptr + b)
    kk = tl.arange(0, MAXDEG_B_PAD)
    vals = tl.zeros((MAXDEG_B_PAD, BLOCK_S), dtype=DT)   # per-edge prefix registers
    temp = lam + tl.zeros((BLOCK_S,), dtype=DT)
    for k in tl.static_range(MAXDEG_B):                  # forward: b2c_e = lam+Σ_before
        e = tl.load(BEDGE_ptr + b * MAXDEG_B + k)
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        nu = tl.load(NU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        vals = tl.where((kk == k)[:, None], temp[None, :], vals)
        temp = temp + nu
    tl.store(POST_ptr + b * S + s_off, temp, mask=s_mask)
    temp2 = tl.zeros((BLOCK_S,), dtype=DT)
    for j in tl.static_range(MAXDEG_B):                  # reverse re-sweep (descending)
        k = MAXDEG_B - 1 - j
        e = tl.load(BEDGE_ptr + b * MAXDEG_B + k)
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        nu = tl.load(NU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        prefix = tl.sum(tl.where((kk == k)[:, None], vals, 0.0), axis=0)
        mu = prefix + temp2
        tl.store(MU_ptr + e_safe * S + s_off, mu, mask=s_mask & real)
        temp2 = temp2 + nu


@triton.jit
def _bp_parity_kernel(EH_ptr, CBIT_ptr, DEG_ptr, GRP_ptr, OKI_ptr,
                      S, C,
                      MAXDEG_C: tl.constexpr, KVEC: tl.constexpr,
                      BLOCK_S: tl.constexpr):
    """Device parity kernel of parity_ok, replacing a host parity chain in one launch (integer, bitwise-equivalent).
    bad[s] = OR_c( (Σ_{e∈c} eh[edge_bit[e], s]) & 1 != grp[s,c] & 1 ) →
    atomically OR-ed into OKI (S,) int32 bad flags (0 = all good); host-side ok = (OKI == 0).
    Bitwise-equivalence argument: the host chain's par[c,s] = the exact int32 scatter_add sum (≤ deg ≤
    793, no overflow), ok = (par&1 == grp&1).all(0); this kernel takes the same sum &1 (Σ mod 2 ≡ XOR,
    exact in GF(2)), and the bad-flag OR is commutative-associative (integer, reduction-order free) ⇒ both paths' ok match bitwise.
    Input shapes: EH (N,S) uint8 = the byte view of eh(post<=0) (bool storage 0/1, same interpretation
    only); CBIT (C,MAXDEG_C) int32 = edge_bit[cedge] (built once at construction); GRP (S,C) uint8 read
    in native layout (stride s*C+c; grp stays L2-hot, and no persistent transpose buffer = no stale bits after a graph2 reinit changed grp); OKI is zeroed by the caller.
    The edge loop is vectorized (KVEC edges/iteration, a (KVEC,BLOCK_S) 2D gather + accumulate, one
    tl.sum reduction after the loop): avoids the scalar edge chain of _bp_check stalling on the A rows
    (deg 481-793); pad edges never enter the loop (bound = deg), masked loads with other=0 contribute nothing to Σ."""
    pid_s = tl.program_id(0)
    c = tl.program_id(1)
    s_off = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_off < S
    kk = tl.arange(0, KVEC)
    deg = tl.load(DEG_ptr + c)
    acc2 = tl.zeros((KVEC, BLOCK_S), dtype=tl.int32)
    for k0 in range(0, deg, KVEC):
        kmask = k0 + kk < deg
        b = tl.load(CBIT_ptr + c * MAXDEG_C + k0 + kk, mask=kmask, other=0)
        ehb = tl.load(EH_ptr + b[:, None] * S + s_off[None, :],
                      mask=kmask[:, None] & s_mask[None, :], other=0)
        acc2 += (ehb != 0).to(tl.int32)
    acc = tl.sum(acc2, axis=0)
    gb = tl.load(GRP_ptr + s_off * C + c, mask=s_mask, other=1)
    bad = ((acc & 1) != (gb & 1).to(tl.int32)).to(tl.int32)
    tl.atomic_or(OKI_ptr + s_off, bad, mask=s_mask)


# ---- Merged-launch kernels (forced groups launched merged; the production lockstep path) ---- #
# Line-for-line the same code as the two kernels above; the only difference: the table/state addressing
# shift introduced by the grid's third dimension g = program_id(2) (deg/cedge/ssign/bedge offset by
# (g*C+c)/(g*N+b); the mu/nu pools take packing-time global edge numbers; the post pool takes (g*N+b) row segments). See the _ForcedMergePack header for the bitwise-equivalence argument.
@triton.jit
def _bp_check_kernel_g(MU_ptr, NU_ptr, SSIGN_ptr, CEDGE_ptr, DEG_ptr,
                       S, E, C, ms,
                       MAXDEG_C: tl.constexpr, BLOCK_S: tl.constexpr,
                       INF_: tl.constexpr, DT: tl.constexpr):
    pid_s = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.program_id(2)
    cc = g * C + c                                     # check number after the group shift
    s_off = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_off < S
    neg_par = tl.zeros((BLOCK_S,), dtype=tl.int32)
    min1 = tl.full((BLOCK_S,), INF_, dtype=DT)
    min2 = tl.full((BLOCK_S,), INF_, dtype=DT)
    deg_c = tl.load(DEG_ptr + cc)                      # scalar loop bound
    for k in range(deg_c):
        e = tl.load(CEDGE_ptr + cc * MAXDEG_C + k)     # global-pool edge number
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        mu = tl.load(MU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        a = tl.abs(mu)
        a = tl.where(real, a, INF_)
        isneg = (mu <= 0.0) & real                      # vendor: <=0 counts as negative
        neg_par = neg_par ^ isneg.to(tl.int32)
        new_min1 = tl.minimum(min1, a)
        a_lt_min1 = a < min1
        min2 = tl.where(a_lt_min1, min1, tl.minimum(min2, a))
        min1 = new_min1
    ssign = tl.load(SSIGN_ptr + cc * S + s_off, mask=s_mask, other=1.0)
    check_sign = tl.where(neg_par == 0, 1.0, -1.0)
    for k in range(deg_c):
        e = tl.load(CEDGE_ptr + cc * MAXDEG_C + k)
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        mu = tl.load(MU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        a = tl.abs(mu)
        self_sign = tl.where(mu > 0.0, 1.0, -1.0)       # b2c==0 → counted as negative
        sign_others = check_sign * self_sign
        is_min1 = a == min1
        min_others = tl.where(is_min1, min2, min1)
        min_others = tl.where(min_others >= INF_, 0.0, min_others)
        nu = ms * ssign * sign_others * min_others
        tl.store(NU_ptr + e_safe * S + s_off, nu, mask=s_mask & real)


@triton.jit
def _bp_bit_vendor_kernel_g(NU_ptr, MU_ptr, POST_ptr, LAM_ptr, BEDGE_ptr,
                            S, E, N,
                            MAXDEG_B: tl.constexpr, MAXDEG_B_PAD: tl.constexpr,
                            BLOCK_S: tl.constexpr,
                            DT: tl.constexpr):
    pid_s = tl.program_id(0)
    b = tl.program_id(1)
    g = tl.program_id(2)
    bb = g * N + b                                     # bit number after the group shift (post-pool row)
    s_off = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_off < S
    lam = tl.load(LAM_ptr + b)                         # lam identical across groups (same priors; asserted at bind time)
    kk = tl.arange(0, MAXDEG_B_PAD)
    vals = tl.zeros((MAXDEG_B_PAD, BLOCK_S), dtype=DT)   # per-edge prefix registers
    temp = lam + tl.zeros((BLOCK_S,), dtype=DT)
    for k in tl.static_range(MAXDEG_B):                  # forward: b2c_e = lam+Σ_before
        e = tl.load(BEDGE_ptr + bb * MAXDEG_B + k)       # global-pool edge number
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        nu = tl.load(NU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        vals = tl.where((kk == k)[:, None], temp[None, :], vals)
        temp = temp + nu
    tl.store(POST_ptr + bb * S + s_off, temp, mask=s_mask)
    temp2 = tl.zeros((BLOCK_S,), dtype=DT)
    for j in tl.static_range(MAXDEG_B):                  # reverse re-sweep (descending)
        k = MAXDEG_B - 1 - j
        e = tl.load(BEDGE_ptr + bb * MAXDEG_B + k)
        real = e >= 0
        e_safe = tl.where(real, e, 0)
        nu = tl.load(NU_ptr + e_safe * S + s_off, mask=s_mask & real, other=0.0)
        prefix = tl.sum(tl.where((kk == k)[:, None], vals, 0.0), axis=0)
        mu = prefix + temp2
        tl.store(MU_ptr + e_safe * S + s_off, mu, mask=s_mask & real)
        temp2 = temp2 + nu


# --------------------------------------------------------------------- #
# Sector data + 42-subproblem syndrome construction                     #
# --------------------------------------------------------------------- #
class SectorSpec:
    """H/A/priors + M_same/M_f[i] + logp + dangling."""

    def __init__(self, H, A, priors):
        H = sp.csr_matrix(H)
        A = sp.csr_matrix(A)
        self.H, self.A = H, A
        self.priors = np.asarray(priors, dtype=np.float64)
        self.m, self.k, self.n = H.shape[0], A.shape[0], H.shape[1]
        self.Ms = sp.vstack((H, A), format="csr", dtype=np.uint8)
        self.Mf = [sp.vstack((H, A.getrow(i)), format="csr", dtype=np.uint8)
                   for i in range(self.k)]
        self.logp = np.log(self.priors / (1.0 - self.priors))
        # dangling: the cheapest column that only flips observable i and hits no detector
        dl = np.full(self.k, -np.inf)
        Hc, Ac = H.tocsc(), A.tocsc()
        for c in np.flatnonzero((np.diff(Hc.indptr) == 0) & (np.diff(Ac.indptr) == 1)):
            o = int(Ac.indices[Ac.indptr[c]])
            dl[o] = max(dl[o], self.logp[c])
        self.dangling = dl


def build_group_syndromes(syn: torch.Tensor, bits: torch.Tensor):
    """syn (B,m) u8, bits (B,k) u8 → (grp (B(1+k), m+k) u8, synf list[(B, m+1) u8]).
    same: [syn|bits]; aug_i: [syn|bits XOR e_i]; forced_i: [syn|1-bits_i]."""
    B, m = syn.shape
    k = bits.shape[1]
    dev = syn.device
    aug_bits = bits.unsqueeze(1) ^ torch.eye(k, dtype=torch.uint8, device=dev).unsqueeze(0)
    syn_same = torch.cat([syn, bits.to(torch.uint8)], 1)
    syn_aug = torch.cat([syn.unsqueeze(1).expand(B, k, m), aug_bits], 2).reshape(B * k, m + k)
    grp = torch.cat([syn_same, syn_aug], 0)
    synf = [torch.cat([syn, (1 - bits[:, i:i + 1].to(torch.uint8))], 1) for i in range(k)]
    return grp, synf


# --------------------------------------------------------------------- #
# Table construction (cached by matrix-content hash; reused across shot batches)     #
# --------------------------------------------------------------------- #
_TABLES: dict = {}


def matrix_key(M) -> str:
    Mc = sp.csr_matrix(M)
    h = hashlib.sha1()
    h.update(str(Mc.shape).encode())
    h.update(np.ascontiguousarray(Mc.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(Mc.indices, dtype=np.int64).tobytes())
    return h.hexdigest()


def get_tables(M, priors):
    """Table constructor (cedge/bedge/deg_c/erow/edge_bit/lam): the pure-numpy RelayTables with
    alpha=1.0, dtype="float64", pre_iter=0, num_sets=0, set_max_iter=0 (table bytes pinned by
    tests/test_decode_tables.py).
    Row degrees 39~793 (the A rows are very wide) → the check kernel loops dynamically on DEG; column-degree bound 10 (statically unrolled)."""
    key = matrix_key(M)
    if key not in _TABLES:
        _TABLES[key] = RelayTables(M, priors, alpha=1.0, dtype="float64",
                                   pre_iter=0, num_sets=0, set_max_iter=0)
    return _TABLES[key]


def resolve_device(device) -> torch.device:
    """Normalizes 'cuda' to the indexed cuda:<current>: a tensor's .device always carries an index,
    while torch.device('cuda') != torch.device('cuda:0') (PyTorch device objects compare by index), so
    the construction-time device-consistency self-check in BpGroupGpu.__init__ only compares equal with an indexed dev."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


# --------------------------------------------------------------------- #
# GPU BP group (one fixed matrix) + row-block state                          #
# --------------------------------------------------------------------- #
class BpGroupGpu:
    def __init__(self, M, priors, dev: torch.device, dtype: str):
        dev = resolve_device(dev)                    # cuda (no index) → cuda:i, comparable in the self-check
        if dev.type != "cuda":
            raise RuntimeError(f"BpGroupGpu is cuda-only (device={dev}); there is no CPU kernel")
        self.t = get_tables(M, priors)
        self.dev, self.dtype = dev, dtype
        self.tdt = TORCH_DT[dtype]
        self.dtl = TL_DT[dtype]
        self.C, self.N, self.E = self.t.n_checks, self.t.n_bits, self.t.n_edges
        self.MAXDEG_C, self.MAXDEG_B = int(self.t.MAXDEG_C), int(self.t.MAXDEG_B)
        # tl.arange needs a power of two: the bit kernel's kk pads to next_pow2 (extra lanes never match)
        self.MAXDEG_B_PAD = 1 << max(0, self.MAXDEG_B - 1).bit_length()
        if int(np.asarray(self.t._deg_c_np).min()) < 2:
            raise AssertionError("degree-1 check row: vendor (±DBL_MAX) and kernel (0) semantics diverge")
        self.cedge = torch.as_tensor(self.t._cedge_np).to(dev)
        self.bedge = torch.as_tensor(self.t._bedge_np).to(dev)
        self.deg_c = torch.as_tensor(self.t._deg_c_np.astype(np.int32)).to(dev)
        self.erow = torch.as_tensor(self.t._erow_np.astype(np.int64)).to(dev)
        self.edge_bit = torch.as_tensor(self.t._edge_bit_np.astype(np.int64)).to(dev)
        # The row-edge table of the device parity kernel (cbit = edge_bit laid out by
        # the row-edge table, (C,MAXDEG_C) int32; pad entries are never consumed -- loop bound = deg).
        self.cbit = (self.edge_bit[self.cedge.clamp_min(0)]
                     .to(torch.int32).contiguous())
        lam = torch.as_tensor(self.t._lam_np)                       # ln((1-p)/p) f64
        self.lam = lam.to(device=dev, dtype=self.tdt)
        init = self.lam[self.edge_bit]
        self.mu_init = init.contiguous()              # flooding init b2c = lam[edge_bit]
        self.logp64 = torch.as_tensor(np.log(np.asarray(priors) / (1.0 - np.asarray(priors))),
                                      dtype=torch.float64).to(dev)  # score weights ln(p/(1-p))
        # construction-time device-consistency self-check
        for nm in ("cedge", "bedge", "deg_c", "erow", "edge_bit",
                   "lam", "mu_init", "logp64"):
            if getattr(self, nm).device != dev:
                raise AssertionError(
                    f"BpGroupGpu tensor {nm} on {getattr(self, nm).device}, expect {dev}")

    def new_state(self, grp: torch.Tensor) -> "GroupState":
        return GroupState(self, grp)


class GroupState:
    """BP state of one group's (R, C) subproblem rows: mu/nu/post device buffers + the lockstep capture ledger."""

    def __init__(self, g: BpGroupGpu, grp: torch.Tensor):
        assert grp.is_contiguous()
        self.g, self.grp = g, grp
        self.R = grp.shape[0]
        dev, tdt = g.dev, g.tdt
        self.ssign = torch.where((grp.to(torch.int32) & 1).t() == 0,
                                 torch.ones((), dtype=tdt, device=dev),
                                 -torch.ones((), dtype=tdt, device=dev)).contiguous()
        self.zero = (grp.sum(1) == 0)
        self.mu = torch.empty(g.E, self.R, dtype=tdt, device=dev)
        self.mu.copy_(g.mu_init.unsqueeze(1).expand(g.E, self.R))
        self.nu = torch.empty(g.E, self.R, dtype=tdt, device=dev)
        self.post = torch.empty(g.N, self.R, dtype=tdt, device=dev)
        self.conv = self.zero.clone()
        self.captured = torch.zeros(g.N, self.R, dtype=torch.bool, device=dev)
        self.iters = torch.zeros(self.R, dtype=torch.long, device=dev)
        self._eh = None
        self._ok = None
        self._oki = None            # parity-kernel bad-flag buffer (lazy)

    def fire(self, block_s: int):
        """One flooding iteration = vendor semantics: the check kernel (exclude-self min-sum) +
        the bit kernel (forward posterior + the hidden reverse column re-sweep for b2c)."""
        g, Rc = self.g, self.R
        grid_s = (Rc + block_s - 1) // block_s
        _bp_check_kernel[(grid_s, g.C)](
            self.mu, self.nu, self.ssign, g.cedge, g.deg_c, Rc, g.E, g.C, 1.0,
            MAXDEG_C=g.MAXDEG_C, BLOCK_S=block_s, INF_=INF, DT=g.dtl)
        _bp_bit_vendor_kernel[(grid_s, g.N)](
            self.nu, self.mu, self.post, g.lam, g.bedge, Rc, g.E, g.N,
            MAXDEG_B=g.MAXDEG_B, MAXDEG_B_PAD=g.MAXDEG_B_PAD,
            BLOCK_S=block_s, DT=g.dtl)
        self._eh = None
        self._ok = None

    def eh(self) -> torch.Tensor:
        if self._eh is None:
            self._eh = self.post <= 0.0          # dec = llr <= 0 (vendor's convention)
        return self._eh

    def parity_ok(self) -> torch.Tensor:
        """M·eh == grp? (exact, integer bitwise-equivalent). The single-launch Triton parity kernel
        (the per-(c,s) comparison of Σ eh &1 against grp&1 atomically OR-ed into a bad
        flag → ok = OKI==0; see the _bp_parity_kernel docstring for the bitwise argument)."""
        if self._ok is None:
            g = self.g
            oki = getattr(self, "_oki", None)
            if oki is None or oki.shape[0] != self.R:
                oki = torch.zeros(self.R, dtype=torch.int32, device=g.dev)
                self._oki = oki
            oki.zero_()
            grid = (triton.cdiv(self.R, PARITY_BLOCK_S), g.C)
            _bp_parity_kernel[grid](
                self.eh().view(torch.uint8), g.cbit, g.deg_c, self.grp,
                oki, self.R, g.C, MAXDEG_C=g.MAXDEG_C, KVEC=PARITY_KVEC,
                BLOCK_S=PARITY_BLOCK_S, num_warps=PARITY_WARPS)
            self._ok = oki == 0
        return self._ok

    def lockstep_check(self) -> torch.Tensor:
        """Vendor per-iteration semantics: act = ~conv; upd = act&ok → first-convergence capture; returns conv.all()."""
        ok = self.parity_ok()
        act = ~self.conv
        upd = act & ok
        self.captured = torch.where(upd.unsqueeze(0), self.eh(), self.captured)
        self.iters = torch.where(act, self.iters + 1, self.iters)
        self.conv = self.conv | ok
        return self.conv.all()

    def finalize(self, mode: str, want_e: bool) -> dict:
        """scores/ok/zero/conv/iters; e = the hard decisions used for scoring (conv rows), eh_final = the final state."""
        zero, conv = self.zero, self.conv                      # conv's initial value includes zero
        ehf = self.eh()
        e_use = self.captured if mode == "lockstep" else ehf
        e_use = torch.where(zero.unsqueeze(0), torch.zeros_like(e_use), e_use)
        sc = torch.empty(self.R, dtype=torch.float64, device=self.g.dev)
        e64 = e_use.to(torch.float64)
        CH = 512
        for c0 in range(0, self.R, CH):
            sc[c0:c0 + CH] = self.g.logp64 @ e64[:, c0:c0 + CH]
        sc = torch.where(conv, sc, torch.full_like(sc, float("nan")))
        out = {"scores": sc, "ok": conv.clone(), "zero": zero.clone(),
               "conv": (conv & ~zero).clone(), "iters": self.iters.clone()}
        if want_e:
            out["e"] = e_use
            out["eh_final"] = torch.where(zero.unsqueeze(0),
                                          torch.zeros_like(ehf), ehf)
        out["post"] = self.post          # final soft posterior (N,R): fail rows = OSD's column-ordered input (pure passthrough, semantics unchanged)
        return out


# --------------------------------------------------------------------- #
# Merged forced launch: table packing + per-wave state pools             #
# --------------------------------------------------------------------- #
class _ForcedMergePack:
    """Table packing of one sector's 10 forced groups (cached once per runner; wave-independent).
    [Packing = a bijective shift; values stay bitwise-identical] group g's cedge/bedge edge numbers
    in [0,E_g) shift to global-pool edge numbers +e_off[g] (pad -1 not shifted); deg/lam/table
    contents are bitwise-identical. The kernel-side consumption is documented in the
    _bp_check_kernel_g/_bp_bit_vendor_kernel_g headers. MAXDEG_C_G / MAXDEG_B_G = the cross-group max
    (each group's table is built padded to its own MAXDEG; after padding to the global max the extra
    columns hold e=-1, always real=False: on the check side the load uses other=0 and the deg loop
    bound still stops at deg_c, so pad columns never enter the loop; on the bit side the extra
    static_range iterations load nu masked with other=0.0 → temp += 0 is an exact no-op and the masked
    mu store never lands -- semantically identical to each group padding itself). lam is bitwise-identical across groups (same priors, same N; asserted at bind time), which is what makes one shared copy possible."""

    def __init__(self, groups: list):
        K = len(groups)
        g0 = groups[0]
        C, N = int(g0.C), int(g0.N)
        dtype = g0.dtype
        dev = g0.dev
        for i, gg in enumerate(groups):
            assert (int(gg.C), int(gg.N)) == (C, N), f"group {i} has a different shape"
            assert gg.dtype == dtype, f"group {i} has a different dtype"
            assert torch.equal(gg.lam, g0.lam), f"group {i} lam differs (merging needs identical priors)"
        # edge-pool layout: group g's segment = [e_off[g], e_off[g]+E_g)
        e_off = []
        tot = 0
        for gg in groups:
            e_off.append(tot)
            tot += int(gg.E)
        self.e_off = e_off
        self.E_total = tot
        self.K, self.C, self.N = K, C, N
        MAXC = max(int(gg.MAXDEG_C) for gg in groups)
        MAXB = max(int(gg.MAXDEG_B) for gg in groups)
        self.MAXDEG_C, self.MAXDEG_B = MAXC, MAXB
        ce = np.full((K, C, MAXC), -1, dtype=np.int32)
        be = np.full((K, N, MAXB), -1, dtype=np.int32)
        dg = np.empty((K, C), dtype=np.int32)
        for i, gg in enumerate(groups):
            c_g = gg.t._cedge_np
            b_g = gg.t._bedge_np
            ce[i, :, :c_g.shape[1]] = c_g
            m = ce[i] >= 0
            ce[i][m] += e_off[i]                       # pad (-1) not involved
            be[i, :, :b_g.shape[1]] = b_g
            m = be[i] >= 0
            be[i][m] += e_off[i]
            dg[i] = gg.t._deg_c_np
        self.cedge_all = torch.as_tensor(ce).to(dev)   # (K,C,MAXC) int32 (np.int32 preserves the type)
        self.bedge_all = torch.as_tensor(be).to(dev)
        self.deg_all = torch.as_tensor(dg).to(dev)
        self.lam = g0.lam                              # identical across groups, shared (the bit kernel addresses by b)
        self.dev = dev
        # packing self-check: each group's shifted cedge non-negative count == the original nnz; the edge-pool ends align
        for i, gg in enumerate(groups):
            n_real = int((self.cedge_all[i] >= 0).sum())
            assert n_real == int(gg.E), f"group {i} cedge packed-edge count {n_real} != E {gg.E}"
            assert int(self.cedge_all[i][self.cedge_all[i] >= 0].min()) == e_off[i]
            assert int(self.cedge_all[i][self.cedge_all[i] >= 0].max()) \
                == e_off[i] + int(gg.E) - 1


class _ForcedBundle:
    """Merged-launch handle for one wave's 10 forced groups (bind once, fire once per iteration).
    bind(states): allocates the mu/nu/post pools and **replaces** each state's mu/nu/post with pool
    views (zero-copy; initial values copied whole from the per-state buffers, bitwise the
    same) and concatenates ssign into a pool; afterwards fire() launches each of check/bit once with
    (grid_s, C, K)/(grid_s, N, K) in place of 10 per-state st.fire() calls (20 kernels per
    iteration → 2). Each state's grp/zero/conv/captured/iters/parity_ok/finalize is untouched (zero
    per-group logic changes). [Bitwise-invariance argument] see the _ForcedMergePack header: identical
    inputs per program (bijective edge-number shift), line-identical kernel bodies, no cross-group reduction, non-overlapping write segments."""

    def __init__(self, runner: "SectorBpGpuRunner", s: int):
        self.runner = runner
        self.s = s
        self.pack = runner._forced_pack(s)
        self.states = None

    def bind(self, states: list):
        assert len(states) == self.pack.K
        self.states = states
        g0 = states[0].g
        dt_msg = g0.tdt
        K, N, C = self.pack.K, self.pack.N, self.pack.C
        R = states[0].R
        assert all(st.R == R for st in states), "forced groups of one wave have differing row counts"
        mu_pool = torch.empty(self.pack.E_total, R, dtype=dt_msg, device=self.pack.dev)
        nu_pool = torch.empty(self.pack.E_total, R, dtype=dt_msg, device=self.pack.dev)
        post_pool = torch.empty(K * N, R, dtype=g0.tdt, device=self.pack.dev)
        for i, st in enumerate(states):
            e0, e1 = self.pack.e_off[i], self.pack.e_off[i] + int(st.g.E)
            mu_pool[e0:e1].copy_(st.mu)                # bitwise initial-value copy
            st.mu = mu_pool[e0:e1]                     # view replacement (the standalone buffer is released)
            st.nu = nu_pool[e0:e1]
            st.post = post_pool[i * N:(i + 1) * N]
        self.mu_pool, self.nu_pool, self.post_pool = mu_pool, nu_pool, post_pool
        # ssign pool (K*C, R): each group's ready-made ssign (C,R) concatenated directly (bitwise the same)
        self.ssign_pool = torch.cat([st.ssign for st in states], 0).contiguous()
        self.R = R

    def fire(self, block_s: int):
        """One merged launch = the 10 groups' check+bit (1 kernel each; kernel bodies line-identical to the per-group versions)."""
        g0 = self.states[0].g
        pk = self.pack
        grid_s = (self.R + block_s - 1) // block_s
        _bp_check_kernel_g[(grid_s, pk.C, pk.K)](
            self.mu_pool, self.nu_pool, self.ssign_pool, pk.cedge_all, pk.deg_all,
            self.R, pk.E_total, pk.C, 1.0,
            MAXDEG_C=pk.MAXDEG_C, BLOCK_S=block_s, INF_=INF, DT=g0.dtl)
        _bp_bit_vendor_kernel_g[(grid_s, pk.N, pk.K)](
            self.nu_pool, self.mu_pool, self.post_pool, pk.lam, pk.bedge_all,
            self.R, pk.E_total, pk.N,
            MAXDEG_B=pk.MAXDEG_B, MAXDEG_B_PAD=1 << max(0, pk.MAXDEG_B - 1).bit_length(),
            BLOCK_S=block_s, DT=g0.dtl)
        for st in self.states:
            st._eh = None
            st._ok = None


# --------------------------------------------------------------------- #
# Batch runner: two sectors × (one M_same group + 10 M_f groups), lockstep schedule     #
# --------------------------------------------------------------------- #
class SectorBpGpuRunner:
    def __init__(self, specs, device="cuda", dtype="float32", block_s=256,
                 chunk_rows=1024, wave=None, max_iter=MAX_ITER):
        self.specs = specs
        self.dev = resolve_device(device)            # 'cuda' → cuda:<current> (indexed)
        self.dtype = dtype
        self.block_s = int(block_s)
        if self.block_s & (self.block_s - 1) or self.block_s < 1:
            raise ValueError(f"block_s must be a power of two (tl.arange constraint), got {self.block_s}")
        self.chunk_rows = int(chunk_rows)
        self.wave = int(wave) if wave else DEFAULT_WAVE[dtype]
        self.max_iter = int(max_iter)
        self.groups = []
        for spec in specs:
            row = [BpGroupGpu(spec.Ms, spec.priors, self.dev, dtype)]
            row += [BpGroupGpu(spec.Mf[i], spec.priors, self.dev, dtype)
                    for i in range(spec.k)]
            self.groups.append(row)
        self.n_launch = 0
        self.n_sync = 0
        self.last_iters_run = None
        self._forced_packs = {}     # merged forced launch: sector-s table-packing cache (lazy)

    def _forced_pack(self, s: int) -> _ForcedMergePack:
        """Merged forced launch: sector s's forced table packing (cached per runner; the tables are wave-independent)."""
        if s not in self._forced_packs:
            self._forced_packs[s] = _ForcedMergePack(self.groups[s][1:])
        return self._forced_packs[s]

    def _decode_lockstep(self, s: int, syn, bits, want_e: bool) -> dict:
        """lockstep: all 21 groups of each wave advance in lockstep; one .cpu() sync per iteration
        batch-checks convergence. Returns = the same group's result (dict) + '_forced' = [each forced
        group's result] (in the same group, the first B rows are same, the last B*k rows are aug). The
        forced segment launches merged (2 kernels for the 10 groups per iteration; only the launch
        structure differs from per-group launches, the arithmetic is the same)."""
        B = syn.shape[0]
        k = self.specs[s].k
        merged = _ForcedBundle(self, s)
        keys = ("scores", "ok", "zero", "conv", "iters")
        ekeys = ("e", "eh_final")
        # Row-order normalization (fixes the multi-wave layout): each wave contributes one contiguous
        # [B_w same | B_w*k aug] block; after a naive cat, same/aug interleave by wave, and the decision
        # combination scores[:B] and the gate's row convention (row B+j*k+i = shot j's aug_i) hold only
        # for a single wave. perm reorders the arrival sequence into the global [B same][B*k aug]; with a single wave perm is the identity (output bitwise-unchanged).
        off = 0
        same_pos, aug_pos = [], []
        for w0 in range(0, B, self.wave):
            Bw = min(self.wave, B - w0)
            same_pos.append(torch.arange(off, off + Bw, device=self.dev))
            aug_pos.append(torch.arange(off + Bw, off + Bw * (1 + k), device=self.dev))
            off += Bw * (1 + k)
        perm = torch.cat(same_pos + aug_pos)
        multi_wave = B > self.wave
        acc = {key: [[] for _ in range(1 + k)] for key in keys}
        acc["post"] = [[] for _ in range(1 + k)]
        for ek in ekeys:
            acc[ek] = [[] for _ in range(1 + k)]
        iters_runs = []
        for w0 in range(0, B, self.wave):
            w1 = min(B, w0 + self.wave)
            grp, synf = build_group_syndromes(syn[w0:w1], bits[w0:w1])
            states = [self.groups[s][0].new_state(grp)]
            states += [self.groups[s][1 + i].new_state(synf[i]) for i in range(k)]
            merged.bind(states[1:])
            it_run = 0
            for _ in range(self.max_iter):
                states[0].fire(self.block_s)   # the same group launches on its own
                merged.fire(self.block_s)      # the 10 forced groups launch as one (2 kernels)
                self.n_launch += 4
                flags = [st.lockstep_check() for st in states]
                alldone = bool(torch.stack(flags).all().item())   # the single sync per iteration
                self.n_sync += 1
                it_run += 1
                if alldone:
                    break
            iters_runs.append(it_run)
            for gi, st in enumerate(states):
                f = st.finalize("lockstep", want_e)
                for key in keys:
                    acc[key][gi].append(f[key])
                acc["post"][gi].append(f["post"])
                if want_e:
                    for ek in ekeys:
                        acc[ek][gi].append(f[ek])
            del states
        self.last_iters_run = float(np.mean(iters_runs))

        def _bundle(gi):
            raw = {key: torch.cat(acc[key][gi]) for key in keys}
            raw["post"] = torch.cat(acc["post"][gi], 1)
            if want_e:
                for ek in ekeys:
                    raw[ek] = torch.cat(acc[ek][gi], 1)
            if gi == 0 and multi_wave:      # same group: wave-interleaved rows → [B same][B*k aug]
                out = {key: raw[key][perm] for key in keys}      # keys are all 1-D
                out["post"] = raw["post"].index_select(1, perm)
                if want_e:                                     # ekeys are 2-D (N,R): reorder by column
                    for ek in ekeys:
                        out[ek] = raw[ek].index_select(1, perm)
                return out
            return raw

        out = _bundle(0)
        out["_forced"] = [_bundle(1 + i) for i in range(k)]
        return out

    def decode_batch(self, syn0, bits0, syn1, bits1, mode: str, keep_e: bool = False) -> dict:
        """syn* (B,m) u8, bits* (B,k) u8 (device-side) → per-sector grouped decoding + the sector combination.
        After device-side assembly one .cpu(): the 6 decision tensors + the 22 groups' status (zero→0/
        conv→1/else→2) merged into a single D2H; the host key "gate_status" = the 22 (R,) int8 numpy
        arrays in gate_store enumeration order (sector s: same → forced×k)."""
        assert mode in VARIANTS
        self.n_launch = 0
        self.n_sync = 0
        B = syn0.shape[0]
        kmax = max(s.k for s in self.specs)
        dev = self.dev
        same = torch.zeros(B, 2, dtype=torch.float64, device=dev)
        aug = torch.zeros(B, 2, kmax, dtype=torch.float64, device=dev)
        forced = torch.zeros(B, 2, kmax, dtype=torch.float64, device=dev)
        augv_all = torch.zeros(B, 2, kmax, dtype=torch.float64, device=dev)
        ok_all = torch.ones(B, dtype=torch.bool, device=dev)
        conv_all = torch.ones(B, dtype=torch.bool, device=dev)
        gate_store = []
        gate_status = []                 # the 22 groups' status (device-side, gate_store order)
        for s, (syn, bits) in enumerate(((syn0, bits0), (syn1, bits1))):
            spec = self.specs[s]
            k = spec.k
            res_same = self._decode_lockstep(s, syn, bits, keep_e)
            res_f = res_same.pop("_forced")
            gate_store.append((res_same, res_f))
            for res in [res_same] + list(res_f):        # status = a pure function of zero/conv
                gate_status.append(torch.where(res["zero"], 1,
                                               torch.where(res["conv"], 2, 3))
                                   .sub(1).to(torch.int8))
            same[:, s] = res_same["scores"][:B]
            aug_sc = res_same["scores"][B:].reshape(B, k)
            ok_all &= res_same["ok"][:B]        # decode_ok looks at same+forced only
            conv_all &= res_same["conv"][:B]
            dang = torch.from_numpy(spec.dangling).to(dev)
            fsc = torch.zeros(B, k, dtype=torch.float64, device=dev)
            for i in range(k):
                fsc[:, i] = res_f[i]["scores"]
                ok_all &= res_f[i]["ok"]
                conv_all &= res_f[i]["conv"]
            augv = torch.fmax(torch.fmax(fsc, aug_sc),          # fmax ignores nan
                              same[:, s].unsqueeze(1) + dang.unsqueeze(0))
            forced[:, s, :k] = fsc
            aug[:, s, :k] = aug_sc
            augv_all[:, s, :k] = augv
        # one merged D2H (6 decisions + 22 status; bool/int8→f64 0/1/2 round-trips exactly)
        sizes = [B * 2, B * 2 * kmax, B * 2 * kmax, B * 2 * kmax, B, B] \
            + [int(t.shape[0]) for t in gate_status]
        flat = torch.cat([same.reshape(-1), forced.reshape(-1), aug.reshape(-1),
                          augv_all.reshape(-1), ok_all.to(torch.float64),
                          conv_all.to(torch.float64)]
                         + [t.to(torch.float64) for t in gate_status])
        flat_h = flat.cpu()                           # ← the assembly's single .cpu()
        o = 0
        parts = []
        for sz in sizes:
            parts.append(flat_h[o:o + sz])
            o += sz
        host = {"same": parts[0].reshape(B, 2),
                "forced": parts[1].reshape(B, 2, kmax),
                "aug": parts[2].reshape(B, 2, kmax),
                "augv": parts[3].reshape(B, 2, kmax),
                "sector_ok_bp": parts[4] > 0.5,
                "bp_conv_all": parts[5] > 0.5,
                "gate_status": [p.to(torch.int8).numpy() for p in parts[6:]]}
        host["n_launch"] = self.n_launch
        host["n_sync"] = self.n_sync + 1        # in-iteration syncs + the single post-assembly .cpu()
        host["gate_store"] = gate_store     # device-side tensors, consumed downstream
        return host
