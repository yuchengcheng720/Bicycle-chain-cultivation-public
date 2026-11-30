# -*- coding: utf-8 -*-
"""Relay-BP batch-lockstep native scheduler (route2production_gpu single route;
the production subset of the authors' GPU development code).

The only path: rs_init → check(0) → bucketed CUDA Graph replay (each graph covers graph_K=sync_every
iterations; each iteration rs_var_csr → rs_fused_cc → rs_capture_ctrl → rs_leg_reset)
→ the cap tail block / an empty active set takes the _graph_eager per-launch leg; sync points run the
in-group active compaction (compact_at=16). The tables come from relay.tables.edge_tables.RelayTables
(pure numpy); the native module (kernels/relay_sched) is built by seam.decode_seam and injected into _MOD.

Execution-layer time cap: iter_cap = min(D.RELAY_ITER_CAP, cap_iters),
cap_iters = pre_iter + num_sets*set_max_iter + 16; shots still active at the cap exit frozen
(last_cap_hit; the capped-shot count last_n_cap_hit = A_dev at the cap, recorded into last_stats["n_cap_hit"]
for the per-wave cap-hit sums); an uncapped round with A_dev≠0 → RuntimeError.

Not included in this package: env switches, the low-precision message-encoding
chain (message buffers are always f32), the var-segment edge-reorder table, non-CSR rs_var / non-fused
rs_conv, capture_act, the non-graph main loop, a permanent fallback on graph-capture failure (a capture failure raises), cross-call overlapping xcall, segment-buffer hand-off, MSVC/lazy compilation.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from route2production_gpu.config import defaults as D
from route2production_gpu.seam.gpu_driver.cuda_graph import device_sync as _dev_sync




#: the native relay_sched module (built and injected by seam.decode_seam; RelayNative(module=) overrides)
_MOD = None

#: the per-shot state set moved by in-group compaction (= the segment-buffer set minus A_dev/hist/syn_buf;
#: syn is handled separately -- eager = the caller's tensor / graph = syn_buf)
_COMPACT_NAMES = ("mu", "nu", "M", "beh", "bw", "leg", "it", "n_it",
                  "nconv", "legs_run", "iters_run", "mism", "active", "act",
                  "leg_reset")   # leg reset: the flag travels with the rows


def _bedge_csr(bedge_np):
    """The per-bit compact adjacency table of RELAY_VAR_CSR (pure numpy, deterministic, ms-to-s).

    bedge_np (N, MAXDEG_B) int, -1 padded → (bptr, bedges):
      bptr (N+1,) int32 row offsets, bedges[bptr[b]:bptr[b+1]] = that bit's edges;
      bedges (E,) int32 original global edge numbers, in-row k-ascending original order (= bedge[b]'s
      valid slots flattened in original order). Semantic basis: the live kernel rs_var_body reads
      bedgeT[k*N+b] slot by slot for k=0..MAXDEG_B-1 and only e>=0 enters the arithmetic (-1 padding
      skipped) → the same-order FMA chain over the compact sequence is bitwise-equivalent; the split-k
      rotation (k=p+kk*P) under "in-row tail padding" gives compact slot j == padded slot k (the valid
      slots are exactly a prefix) → the chain assignment is likewise bitwise-equivalent. In-row tail
      padding is asserted here (guaranteed by the relay_triton.py:270-276 construction; a non-tail -1 is rejected, never silently accepted)."""
    bedge = np.asarray(bedge_np)
    if bedge.ndim != 2:
        raise ValueError(f"bedge_np must be (N, MAXDEG_B), got {bedge.shape}")
    valid = bedge >= 0
    # tail-padding assertion: once a row shows -1, everything after must be -1 (the valid bits are a
    # prefix; the illegal form = a valid bit after a -1, i.e. ~v[k] & v[k+1]; the legal boundary of a
    # valid prefix v[d-1]→¬v[d] is not that form)
    if valid.shape[1] > 1 and (~valid[:, :-1] & valid[:, 1:]).any():
        bad = int(np.argmax((~valid[:, :-1] & valid[:, 1:]).any(axis=1)))
        raise RuntimeError(
            f"bedge row {bad} has a non-tail -1 (gap padding): the compact-slot j==padded-slot "
            "k identity fails; CSR construction rejected (the table contract = relay_triton tail padding)")
    deg = valid.sum(axis=1, dtype=np.int64)              # (N,)
    E = int(deg.sum())
    if E == 0:
        raise ValueError("bedge_np has no valid edges")
    bptr = np.zeros(deg.shape[0] + 1, dtype=np.int64)
    np.cumsum(deg, out=bptr[1:])                         # row offsets (endpoint included)
    bedges = bedge[valid].astype(np.int32)               # flattened k-ascending in original order
    if int(bedges.shape[0]) != E or int(bptr[-1]) != E:
        raise RuntimeError("CSR construction closure corrupted (bptr[-1] != E)")
    return bptr.astype(np.int32), bedges


class RelayNative:
    """Batch-lockstep segmented native scheduler (table source RelayTables; interface aligned with relay_gpu.RelayGpu)."""

    def __init__(self, tables, A=None, device="cuda", module=None):
        """tables = relay.tables.edge_tables.RelayTables (pure-numpy table source);
        A = the observation matrix (scipy sparse, may be None); module = the native relay_sched module
        (defaults to the _MOD injected by decode_seam). All scheduling parameters come from config constants."""
        self.tables = tables
        self.A = A
        self.device = str(device)
        self.fma_mode = D.RELAY_FMA_MODE        # the production value, frozen as a constant (=3)
        self.wtree = D.RELAY_WTREE              # the production value, frozen as a constant (=0)
        self.wpb = D.RELAY_WARPS_PER_BLOCK
        self.vt = D.RELAY_VAR_THREADS
        self.sync_every = D.RELAY_SYNC_EVERY
        self.compact_at = D.RELAY_COMPACT_AT
        self.compactions = 0        # this round's compaction count (recorded into last_stats)
        self.graph_K = max(1, self.sync_every)   # iterations per graph = the sync-cadence semantics
        self._graphs = {}          # (S,bucket,...) -> rec
        self._graph_gen = None     # buffer-pointer signature (generation invalidation)
        self._graph_warm = False
        self._graph_stats = None
        self._cap_stream = None
        self.mod = module if module is not None else _MOD
        if self.mod is None:
            raise RuntimeError("relay_sched native module not injected: bootstrap via seam.decode_seam first")
        dev = torch.device(self.device)
        assert dev.type == "cuda"
        (ebit, cedge, cbit, deg, degmax, order, gamma_all,
         wllr) = tables.mega_arrays()
        (self.ebit, self.cedge, self.cbit, self.deg, self.degmax, self.order,
         self.gamma_all, self.wllr) = (torch.as_tensor(x).to(dev) for x in
                                       (ebit, cedge, cbit, deg, degmax, order,
                                        gamma_all, wllr))
        self.lam = torch.as_tensor(tables._lam_np, dtype=torch.float32).to(dev)   # (N,) fp32
        self.bedgeT = torch.as_tensor(tables._bedge_np, dtype=torch.int32).to(
            dev).t().contiguous()                          # (MDB, N) k-major
        self.MAXDEG_C = int(self.cedge.shape[1])
        self.MAXDEG_B = int(self.bedgeT.shape[0])
        self.E, self.N, self.C = (int(tables.n_edges), int(tables.n_bits),
                                  int(tables.n_checks))
        self._build_csr_tables(tables, dev)          # CSR (self-check + bitwise restoration of bedgeT)
        self.n_legs = 1 + int(tables.num_sets)
        self.pre_iter = int(tables.pre_iter)
        self.set_max_iter = int(tables.set_max_iter)
        self.stop_nconv = int(tables.stop_nconv)
        self.ms = float(tables.ms)
        self.cap_iters = self.pre_iter + int(tables.num_sets) * self.set_max_iter + 16
        # the execution-layer time cap = min(D.RELAY_ITER_CAP, cap_iters);
        # the constant 0/None means the full budget (= cap_iters); the hist buffer still allocates cap_iters+1.
        _raw_cap = D.RELAY_ITER_CAP
        self.iter_cap = (self.cap_iters if _raw_cap in (None, 0)
                         else min(int(_raw_cap), self.cap_iters))
        self.mirror = torch.empty(1, dtype=torch.int32, pin_memory=True)
        self._mirror_np = self.mirror.numpy()
        self._mirror_ptr = self.mirror.data_ptr()
        # the device-side iteration counter (S-independent → resident, never reallocated, not in the segment-buffer set)
        self.iter_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        # the last-block arrival counter of the folded launch (self-zeroed by the last block of
        # every merged launch; decode_round additionally zeroes it host-side each round as a double safeguard; enters the graph signature key)
        self.fold_ctr = torch.zeros(1, dtype=torch.int32, device=dev)
        self._empty_i32 = torch.empty(0, dtype=torch.int32, device=dev)
        self._buf_S = 0
        self._lo_cache = {}
        self.last_stats = None
        self.last_global_iters = None
        self.last_cap_hit = None       # whether last round exited at the cap (for bookkeeping)
        self.last_n_cap_hit = None     # last round's capped frozen-exit shot count (= A_dev at the cap)
        self._empty_f32 = torch.empty(0, dtype=torch.float32, device=dev)
        self._ensure_buffers(1)


    def _build_csr_tables(self, tables, dev):
        """RELAY_VAR_CSR: the per-bit compact adjacency table (once at construction; built in CPU
        numpy then uploaded; coexists with bedgeT, not mutually exclusive; sole consumer = rs_var_csr).

        bptr (N+1,) int32 + bedges (E,) int32 (original global edge numbers, k-ascending order).
        Consistency self-check (CPU, one-off, ~3M int comparisons, milliseconds): rebuild the
        (MAXDEG_B, N) padded table from the CSR and compare element-wise against the self.bedgeT the
        live kernel actually dereferences (including -1 padding bits) -- the proof that CSR ↔ bedgeT restore each other bitwise."""
        t0 = time.perf_counter()
        bptr_np, bedges_np = _bedge_csr(tables._bedge_np)
        self.csr_build_s = round(time.perf_counter() - t0, 3)
        if (int(bptr_np.shape[0]) != self.N + 1
                or int(bedges_np.shape[0]) != self.E):
            raise RuntimeError(
                f"CSR size mismatch: bptr={bptr_np.shape[0]} (expected {self.N + 1}) /"
                f"bedges={bedges_np.shape[0]} (expected E={self.E})")
        # CSR → padded-table rebuild, reconciled against the bedgeT the live kernel uses (element-wise, padding included)
        deg = np.diff(bptr_np.astype(np.int64))                # (N,)
        k = np.arange(self.MAXDEG_B, dtype=np.int64)[None, :]  # (1, MDB)
        idx = bptr_np[:-1].astype(np.int64)[:, None] + k       # (N, MDB)
        inrange = k < deg[:, None]                             # the valid prefix
        recon = np.where(inrange,
                         bedges_np[np.minimum(idx, self.E - 1)], -1)
        bt_np = self.bedgeT.cpu().numpy()                      # (MDB, N)
        if not np.array_equal(recon.T.astype(np.int32), bt_np):
            raise RuntimeError("the CSR-rebuilt padded table != bedgeT (bitwise restoration failed)")
        self.bptr = torch.as_tensor(bptr_np, device=dev)       # (N+1,) i32
        self.bedges = torch.as_tensor(bedges_np, device=dev)   # (E,) i32


    # ------------------------------------------------------------------ #
    def _ensure_buffers(self, S):
        if S <= self._buf_S:
            return
        dev = torch.device(self.device)
        # message buffers are always float32 (KERNEL_INTERFACE: mu/nu f32 (S,E))
        self.mu = torch.empty((S, self.E), dtype=torch.float32, device=dev)
        self.nu = torch.empty((S, self.E), dtype=torch.float32, device=dev)
        self.M = torch.empty((S, self.N), dtype=torch.float32, device=dev)
        self.beh = torch.empty((S, self.N), dtype=torch.float32, device=dev)
        self.bw = torch.empty((S,), dtype=torch.float32, device=dev)
        self.leg = torch.empty((S,), dtype=torch.int32, device=dev)
        self.it = torch.empty((S,), dtype=torch.int32, device=dev)
        self.n_it = torch.empty((S,), dtype=torch.int32, device=dev)
        self.nconv = torch.empty((S,), dtype=torch.int32, device=dev)
        self.legs_run = torch.empty((S,), dtype=torch.int32, device=dev)
        self.iters_run = torch.empty((S,), dtype=torch.int32, device=dev)
        self.mism = torch.zeros((S,), dtype=torch.int32, device=dev)
        self.active = torch.empty((S,), dtype=torch.uint8, device=dev)
        self.act = torch.empty((S,), dtype=torch.int32, device=dev)
        # the leg-boundary reset flag. control sets it to 1 on a leg switch;
        # rs_init zeroes it every round; after the rs_leg_reset kernel consumes it, the next round's control entry clears it.
        self.leg_reset = torch.zeros((S,), dtype=torch.int32, device=dev)
        self.A_dev = torch.empty((1,), dtype=torch.int32, device=dev)
        self.hist = torch.zeros((self.cap_iters + 1,), dtype=torch.int32,
                                device=dev)
        # RS_GRAPHS: the persistent syndrome buffer (the syn pointer baked into graphs; filled by
        # copy_ each round -- the byte content matches a per-round fresh tensor, bitwise-neutral)
        self.syn_buf = torch.empty((S, self.C), dtype=torch.uint8, device=dev)
        self._buf_S = S

    def _compact_active(self, A, S, syn, idx_l):
        """The row-move step of the two-stage in-group active compaction (see the compact_at block in the
        module header): moves every per-shot state of the surviving active shots enumerated by idx_l (=
        the long view of act[0:A]) in place into the buffer prefix [0,A); dead rows' active zeroed, act
        reset to identity, A_dev/mirror re-set. Call sites = sync points (the mirror is fresh; the active
        set shrinks monotonically, so act[0:A] is the full active set). A pure row permutation + zero
        changes to the iteration sequence → every output bitwise-unchanged (the bitwise argument mirrors
        the difficulty sort: act[] indirect addressing; a shot's evolution is independent of its row). Returns (A, {name: narrowed slice}, the new syn)."""
        dev = torch.device(self.device)
        if getattr(self, "_arng", None) is None or \
                int(self._arng.numel()) < S:
            self._arng = torch.arange(S, dtype=torch.int32, device=dev)
        for nm in _COMPACT_NAMES:
            base = getattr(self, nm)             # the full buffer (un narrowed)
            if base is None:
                continue
            base[:A] = base[idx_l]               # advanced indexing materializes a temporary first; alias-safe
        self.act[:A] = self._arng[:A]            # after compaction act = identity
        self.active[A:S] = 0                     # dead rows zeroed (control scans t<S)
        self.A_dev.fill_(A)
        self._mirror_np[0] = A
        self.compactions += 1
        out = {nm: getattr(self, nm)[:A] for nm in _COMPACT_NAMES}
        if syn is not None:
            if syn.data_ptr() == self.syn_buf.data_ptr():
                # syn-buffer fix:
                # the graph path (syn=syn_buf) compacts rows **in place into the persistent syn_buf prefix**,
                # keeping the pointer stable at the syn_buf base -- before the fix syn[idx_l].contiguous()
                # allocated fresh and swapped the pointer; the graph cache key lacks the syn pointer → the
                # replay read freed memory (newly exposed by the production 15×16 conjunction; gates and
                # small chunks hit it often). Advanced indexing materializes the temporary first, self-alias-safe; the output is bitwise-unchanged.
                self.syn_buf[:A] = syn[idx_l]
                syn = self.syn_buf[:A]
            else:
                # the eager path (syn = the caller's tensor): no graph-cache coupling, keeps the current behavior.
                syn = syn[idx_l].contiguous()
        return A, out, syn

    _COMPACT_OUT = (("beh", "beh"), ("bw", "bw"), ("nconv", "nconv"),
                    ("legs_run", "legs"), ("iters_run", "iters"))

    def _compact_step(self, A, S, syn):
        """One compaction step (called at sync points): (1) snapshot the output fields (full-width clone
        on first compaction); (2) scatter the **current final values** of the non-surviving rows (the
        shots retired since the last compaction) back into the snapshot via _rmap -- idempotent
        (re-scattering a settled row writes the same value); otherwise a later compaction reclaiming rows
        [0,A) would overwrite their final values (proven by rv_dbg_compact2: late-retired shots' nconv/
        iters were destroyed); (3) compose the row map + move the rows. State lives in self._rsnap/_rmap (within-round temporaries; decode is serial). Returns (A, the new S, the slice dict, syn)."""
        idx_l = self.act[:A].to(torch.int64)
        if self._rsnap is None:
            # first compaction: full-width snapshot (beh (S,N) is the main term; retired shots never change in place again)
            self._rsnap = dict(beh=self.beh[:S].clone(),
                               bw=self.bw[:S].clone(),
                               nconv=self.nconv[:S].clone(),
                               legs=self.legs_run[:S].clone(),
                               iters=self.iters_run[:S].clone())
        mask = torch.ones(S, dtype=torch.bool,
                          device=idx_l.device)
        mask[idx_l] = False
        dead = mask.nonzero(as_tuple=False).flatten()   # the non-surviving rows within [0,S)
        if int(dead.numel()):
            m_dead = self._rmap[dead]                   # original row numbers
            for nm, sk in self._COMPACT_OUT:
                self._rsnap[sk][m_dead] = getattr(self, nm)[dead]
        self._rmap[:A] = self._rmap[idx_l]       # permutation composition (compacted space → original rows)
        A, out, syn = self._compact_active(A, S, syn, idx_l)
        return A, A, out, syn

    def _compact_scatter_return(self, S, beh, bw, nconv, legs_run, iters_run):
        """End-of-round scatter: the compacted-space output fields are written back through _rmap into
        the snapshot's original rows, returning the full-width original-order quintuple (not taken when no compaction fired; the return is then unchanged)."""
        m = self._rmap[:S]
        self._rsnap["beh"][m] = beh[:S]
        self._rsnap["bw"][m] = bw[:S]
        self._rsnap["nconv"][m] = nconv[:S]
        self._rsnap["legs"][m] = legs_run[:S]
        self._rsnap["iters"][m] = iters_run[:S]
        r = self._rsnap
        self._rsnap = None
        self._rmap = None
        return r["beh"], r["bw"], r["nconv"], r["legs"], r["iters"]


    # ------------------------------------------------------------------ #
    def _lo(self):
        if self.A is None:
            return None
        t = self._lo_cache.get(self.device)
        if t is None:
            t = torch.as_tensor(self.A.toarray().astype(np.float32),
                                device=self.device)
            self._lo_cache[self.device] = t
        return t

    # ------------------------------------------------------------------ #
    @staticmethod
    def _pow2ceil(x):
        """The smallest power of two ≥ x (the bucket bound; the probe_relay_events bucket_pow2 convention)."""
        return 1 if x <= 1 else 1 << (int(x) - 1).bit_length()

    def _round_sync(self) -> None:
        """Mirror-fresh sync point (block/round tail): device-level sync (gpu_driver.cuda_graph.device_sync,
        inside the capture-window lock)."""
        _dev_sync()

    def _vstg_arg(self, A_ub):
        """vstg launch argument: A_ub≤4 → 2 (VCAP32), else 1 (VCAP16); the two variants are mutually bitwise-identical."""
        return 2 if A_ub <= 4 else 1

    def _launch_iteration(self, c, A_ub, t, stream):
        """The launch sequence of one global iteration (4 launches: rs_var_csr → rs_fused_cc → rs_capture_ctrl
        → rs_leg_reset). Shared by the graph-capture body and the tail-block leg; A_ub = the grid bound
        (graph = the bucket bound, tail block = A_host's stale bound). Returns the kernel count launched."""
        m = self.mod
        gb_var = (A_ub * self.N + self.vt - 1) // self.vt
        m.rs_var_csr(c["mu"], c["nu"], c["M"], self.lam, self.gamma_all,
                     self.bptr, self.bedges, c["leg"], c["act"],
                     c["A_dev"], self.fma_mode, 1, gb_var,
                     self.vt, stream, self._vstg_arg(A_ub))
        gb_cc = (2 * A_ub * self.C + self.wpb - 1) // self.wpb
        m.rs_fused_cc(c["mu"], c["nu"], c["cedge"], self.cbit, self.deg,
                      c["syn"], c["M"], c["mism"], c["act"], c["A_dev"],
                      self.ms, self.MAXDEG_C, gb_cc, self.wpb, stream)
        # RS_CTRL_FOLD: capture+control merged launch -- control
        # runs in the last-finishing block (kernel.cu rs_capture_ctrl
        # ordering proof). One launch replaces the pair; outputs bitwise
        # equal to the separate-launch form.
        m.rs_capture_ctrl(c["M"], self.wllr, c["beh"], c["bw"],
                          self._empty_f32, c["mism"], c["active"],
                          c["act"], c["A_dev"], A_ub, c["leg"], c["it"],
                          c["n_it"], c["nconv"], c["legs_run"],
                          c["iters_run"], self._mirror_ptr, c["hist"],
                          c["idv"], self.n_legs, self.pre_iter,
                          self.set_max_iter, self.stop_nconv, t,
                          self.fold_ctr, self.wtree, stream, c["leg_reset"])
        # leg reset: the leg-boundary reset (for flagged shots: mu<-init(lam), nu<-f(lam); must run after
        # control and before the next round's check/var -- the eager and graph paths launch it uniformly
        # here, and graph capture carries this node automatically; shots without the flag early-exit in this kernel)
        gb_rst = (A_ub * self.C + self.wpb - 1) // self.wpb
        m.rs_leg_reset(c["mu"], c["nu"], self.lam, self.ebit, c["cedge"],
                       self.deg, c["syn"], c["leg_reset"], c["act"], c["A_dev"],
                       self.ms, self.MAXDEG_C, gb_rst, self.wpb, stream)
        return 4

    def _graph_signature(self, S, ebit, cedge, bedgeT):
        """The signature of all device/pinned pointers baked into a graph (S enters the key explicitly);
        an _ensure_buffers reallocation changes the signature → drop every graph and re-capture."""
        ps = [self._mirror_ptr, self.iter_dev.data_ptr(),
              self.fold_ctr.data_ptr()]
        for t in (self.mu, self.nu, self.M, self.beh, self.bw, self.leg,
                  self.it, self.n_it, self.nconv, self.legs_run,
                  self.iters_run, self.mism, self.active, self.act,
                  self.leg_reset, self.A_dev, self.hist, self.syn_buf,
                  ebit, cedge, self.cbit, self.deg, self.gamma_all,
                  self.wllr, self.lam):
            ps.append(t.data_ptr())
        ps.append(self.bptr.data_ptr())
        ps.append(self.bedges.data_ptr())
        return (S, tuple(ps))

    def _graph_drop_all(self):
        """Drop every cached graph (destroy exec/graph; best-effort, a destroy failure never raises)."""
        if self._graphs:
            m = self.mod
            try:
                _dev_sync()
            except Exception:                                  # noqa: BLE001
                pass
            for rec in self._graphs.values():
                try:
                    m.gph_destroy(rec["graph"], rec["exec"])
                except Exception:                              # noqa: BLE001
                    pass
            self._graphs = {}

    def _graph_warmup(self, c):
        """Pre-capture idle warm-up: one launch per kernel about to be captured (settles lazily loaded
        modules), all on scratch buffers or a scratch A_dev -- no real decode state is touched. (Capture
        itself only records, never executes, but module loading/initialization must happen outside the
        capture window; the relay equivalent of osd's _capture_chunk_graph side-stream warm-up -- the
        relay iteration is continue-semantics, so real data cannot warm it up; hence scratch.)"""
        m = self.mod
        dev = torch.device(self.device)
        st = torch.cuda.current_stream().cuda_stream
        zA = torch.zeros(1, dtype=torch.int32, device=dev)
        w_mu = torch.zeros((1, self.E), dtype=torch.float32, device=dev)
        w_M = torch.zeros((1, self.N), dtype=torch.float32, device=dev)
        w_f = torch.zeros(1, dtype=torch.float32, device=dev)
        w_i = torch.zeros(1, dtype=torch.int32, device=dev)
        w_u8 = torch.zeros(1, dtype=torch.uint8, device=dev)
        w_syn = torch.zeros((1, self.C), dtype=torch.uint8, device=dev)
        w_pin = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        w_idv = torch.zeros(1, dtype=torch.int32, device=dev)
        m.rs_init(w_mu, w_M, w_M, w_f, w_i, w_i, w_i, w_i, w_i, w_i, w_i,
                  w_u8, w_i, zA, w_pin.data_ptr(), self.lam, c["ebit"],
                  self.pre_iter, st, w_i)
        m.rs_check(w_mu, w_mu, c["cedge"], self.deg, w_syn, w_i, zA,
                   self.ms, self.MAXDEG_C, 1, self.wpb, st)
        # the warm-up must cover every vstg kernel form the capture will use (VCAP32 and
        # VCAP16 -- buckets 1..4 use 2, buckets ≥8 use 1); the modules/kernels must settle outside
        # the capture window (the graph warm-up discipline). Order = the iteration order (1, 2) of the source set {2, 1}.
        for vs in (1, 2):
            m.rs_var_csr(w_mu, w_mu, w_M, self.lam, self.gamma_all,
                         self.bptr, self.bedges, w_i, w_i, zA,
                         self.fma_mode, 1, 1, self.vt, st, vs)
        m.rs_fused_cc(w_mu, w_mu, c["cedge"], self.cbit, self.deg,
                      w_syn, w_M, w_i, w_i, zA, self.ms, self.MAXDEG_C,
                      1, self.wpb, st)
        m.rs_capture(w_M, self.wllr, w_M, w_f, self._empty_f32, w_i, w_u8,
                     self.wtree, w_i, zA, 1, 1, st)
        m.rs_control(w_i, w_i, w_i, w_i, w_i, w_i, w_i, w_u8, w_i, zA,
                     w_pin.data_ptr(), self._empty_i32, w_idv, self.n_legs,
                     self.pre_iter, self.set_max_iter, self.stop_nconv, -1,
                     st, w_i)
        m.rs_capture_ctrl(w_M, self.wllr, w_M, w_f, self._empty_f32, w_i,
                          w_u8, w_i, zA, 1, w_i, w_i, w_i, w_i, w_i, w_i,
                          w_pin.data_ptr(), self._empty_i32, w_idv,
                          self.n_legs, self.pre_iter, self.set_max_iter,
                          self.stop_nconv, -1, w_i, 0, st, w_i)
        m.rs_leg_reset(w_mu, w_mu, self.lam, c["ebit"], c["cedge"], self.deg,
                       w_syn, w_i, w_i, zA, self.ms, self.MAXDEG_C, 1,
                       self.wpb, st)
        _dev_sync()
        self._graph_warm = True

    def _graph_capture(self, bucket, c):
        """Side-stream THREAD_LOCAL capture of the K-iteration sequence (records only, never executes).
        The grid freezes the bucket bound; pointers = persistent buffers/tables (signature invalidation in _graph_signature)."""
        m = self.mod
        if not self._graph_warm:
            self._graph_warmup(c)
        if self._cap_stream is None:
            self._cap_stream = torch.cuda.Stream()
        stc = self._cap_stream
        _dev_sync()
        stc.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stc):
            sid = stc.cuda_stream
            m.gph_begin(sid)          # THREAD_LOCAL mode (kernel.cu)
            try:
                for _ in range(self.graph_K):
                    self._launch_iteration(c, bucket, -1, sid)
            except Exception:
                try:                   # an aborted capture must EndCapture to restore the stream state
                    m.gph_end(sid)
                except Exception:                              # noqa: BLE001
                    pass
                raise
            g = m.gph_end(sid)
        torch.cuda.current_stream().wait_stream(stc)
        _dev_sync()
        ex = m.gph_instantiate(g)
        return dict(graph=g, exec=ex, bucket=int(bucket),
                    K=int(self.graph_K))

    def _graph_for(self, bucket, c):
        """Lazily capture / fetch a graph. Capture or instantiation failure → re-raise as-is (no per-launch fallback)."""
        # key = (S, bucket, captured kernel-shape parameters); the VCAP choice is a deterministic function of the bucket, no need to key it
        key = (c["S"], int(bucket), self.fma_mode, self.wtree, self.wpb,
               self.vt)
        rec = self._graphs.get(key)
        if rec is not None:
            return rec
        t0 = time.perf_counter()
        try:
            rec = self._graph_capture(bucket, c)
        except Exception as e:                                  # noqa: BLE001
            raise RuntimeError(f"relay graph capture failed (bucket={bucket}): {e!r}") from e
        rec["capture_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        # probe: the syn pointer baked at capture goes into rec,
        # compared and counted against the current c["syn"] before each replay (constantly 0 after the syn-buffer fix; observation with zero behavioral impact).
        rec["syn_ptr"] = c["syn"].data_ptr()
        self._graphs[key] = rec
        if self._graph_stats is not None:
            self._graph_stats["captures"] += 1
        return rec

    def _graph_eager(self, t, cap, A_host, c, stream, gstats):
        """The graph path's per-launch leg (cap tail block < K, or the active set already empty): the
        sequence matches the graph body; hist walks the same iter_dev counting chain. Returns (t, A_host, c["S"]) (S is returned through the in-group compaction)."""
        m = self.mod
        mirror = self._mirror_np
        while t < cap:
            gstats["launch_calls"] += self._launch_iteration(c, A_host, t,
                                                             stream)
            gstats["eager_iters"] += 1
            t += 1
            a = int(mirror[0])
            if a < A_host:
                A_host = a
            if t % self.sync_every == 0:
                self._round_sync()  # fresh mirror + natural queue-backpressure throttling
                a = int(mirror[0])
                if a < A_host:
                    A_host = a
                # Two-stage in-group compaction (compact_at): c's slices/keys rebind on narrowing (the same
                # _compact_step as the main loop; see the decode_round graph-branch note)
                if (self.compact_at and 0 < A_host <= self.compact_at
                        and A_host < c["S"]):
                    A_host, S_new, sl, syn = self._compact_step(
                        A_host, c["S"], c["syn"])
                    c["S"] = S_new
                    c["syn"] = syn
                    for _k in _COMPACT_NAMES:
                        c[_k] = sl[_k]
            if A_host == 0:
                break
        # return the compacted S -- if only c["S"] were updated,
        # decode_round's local S would go stale, and the end-of-round _compact_scatter_return used the
        # stale S's _rmap[:S], duplicating survivor rows (index_put with duplicate indices has an
        # undefined CUDA write order → a survivor's final value could be overwritten by its pre-compaction value).
        return t, A_host, c["S"]

    # ------------------------------------------------------------------ #
    def decode_round(self, syn_u8):
        """One full lockstep decode (syn_u8 = (S,C) uint8, rows already in degree-sorted order).
        check(0) pre-fires; inside iterations var→fused[conv(t)+check(t+1)]; the iteration sequence runs
        bucketed graph replay, the cap tail block takes _graph_eager. The loop bound cap = iter_cap."""
        m = self.mod
        S = int(syn_u8.shape[0])
        self._ensure_buffers(S)
        # ---- two-stage in-group compaction round state (_rsnap built on first compaction) ----
        self._rsnap = None
        self._rmap = (torch.arange(S, dtype=torch.int64,
                                   device=torch.device(self.device))
                      if self.compact_at else None)
        self.compactions = 0
        # slice to the current S (buffers are reusable for smaller batches; slices stay contiguous)
        mu, nu = self.mu[:S], self.nu[:S]
        M, beh, bw = self.M[:S], self.beh[:S], self.bw[:S]
        leg, it, n_it = self.leg[:S], self.it[:S], self.n_it[:S]
        nconv, legs_run, iters_run = (self.nconv[:S], self.legs_run[:S],
                                      self.iters_run[:S])
        mism, active, act = self.mism[:S], self.active[:S], self.act[:S]
        lres = self.leg_reset[:S]     # leg reset: the leg-boundary reset flag (sliced to S)
        A_dev = self.A_dev
        C, N, E = self.C, self.N, self.E
        ebit, cedge, bedgeT = self.ebit, self.cedge, self.bedgeT
        # the fold counter zeroes every round (the merged launch's last block self-zeroes; double safeguard here)
        self.fold_ctr.zero_()
        # ---- RS_GRAPHS: the launch-stream formal (default context = legacy default stream 0,
        # the same as a streamless <<<>>> launch; graph capture/replay share the same formal) ----
        stream = torch.cuda.current_stream().cuda_stream
        gstats = dict(captures=0, replays=0, eager_iters=0,
                      launch_calls=0, buckets=[], stale_replays=0)   # probe counters (observation only)
        self._graph_stats = gstats
        # the persistent syn (the graph-baked pointer; content byte-identical to syn_u8)
        self.syn_buf[:S].copy_(syn_u8)
        syn = self.syn_buf[:S]
        idv = self.iter_dev
        idv.zero_()                # zero the device iteration counter (the graph path's hist uses it)
        sig = self._graph_signature(S, ebit, cedge, bedgeT)
        if sig != self._graph_gen:
            self._graph_drop_all()  # buffer generation invalidated: drop the graphs and re-capture
            self._graph_gen = sig
        self._mirror_np[0] = S          # host pre-set (rs_init rewrites the same value; monotone baseline)
        m.rs_init(mu, M, beh, bw, leg, it, n_it, nconv, legs_run, iters_run,
                  mism, active, act, A_dev, self._mirror_ptr, self.lam,
                  ebit, self.pre_iter, stream, lres)
        A_host = S
        gb = (S * C + self.wpb - 1) // self.wpb
        m.rs_check(mu, nu, cedge, self.deg, syn, act, A_dev,
                   self.ms, self.MAXDEG_C, gb, self.wpb, stream)
        gstats["launch_calls"] += 2
        mirror = self._mirror_np
        # the execution-layer time cap N* = min(D.RELAY_ITER_CAP, cap_iters)
        # (constant 10000; ≥ cap_iters means the full budget → the loop bound is cap_iters).
        # The graph-path main loop and the _graph_eager tail block both go through this cap -- one loop-bound
        # source; the gamma_all/hist buffers and the active-set machinery are untouched (the cap merely ends the loop early; capped shots freeze their prefix state).
        cap = self.iter_cap
        # ---- bucketed graph path: each block = one graph replay (K=sync_every iterations) +
        # a hard sync at the block tail (matching the sync_every=64 semantics) + monotone mirror convergence.
        # The tail block (cap-t<K) and an empty active set go per-launch (_graph_eager), preserving the
        # cap semantics (the hist bound) and the same iter_dev counting chain as the graph blocks. ----
        c = dict(S=S, mu=mu, nu=nu, M=M, beh=beh, bw=bw, leg=leg, it=it,
                 n_it=n_it, nconv=nconv, legs_run=legs_run,
                 iters_run=iters_run, mism=mism, active=active, act=act,
                 leg_reset=lres, A_dev=A_dev, syn=syn, ebit=ebit,
                 cedge=cedge, bedgeT=bedgeT, hist=self.hist, idv=idv)
        K = self.graph_K
        t = 0
        while t < cap:
            if cap - t < K or A_host <= 0:
                t, A_host, S = self._graph_eager(t, cap, A_host, c, stream,
                                                 gstats)  # S returned
                break
            bucket = self._pow2ceil(A_host)
            rec = self._graph_for(bucket, c)
            # stale_replays probe: the syn pointer baked at
            # capture vs the current c["syn"] pointer; a mismatch = a stale replay
            # (constantly 0 after the syn-buffer fix; the counter only observes, zero behavioral impact).
            if rec.get("syn_ptr") != c["syn"].data_ptr():
                gstats["stale_replays"] += 1
            m.gph_launch(rec["exec"], stream)
            gstats["replays"] += 1
            gstats["launch_calls"] += 1
            gstats["buckets"].append(int(bucket))
            t += K
            self._round_sync()  # block-tail sync: fresh mirror (bucket lag ≤ K)
            a = int(mirror[0])
            if a < A_host:
                A_host = a
            # Two-stage in-group compaction (compact_at). c["S"] enters the key too: after compaction
            # the control thread count (S = the slice width) changes → a new (S, bucket) key captures
            # separately, preventing a graph captured for another shape (a large-S control shape) from being replayed wrongly by a small-S round.
            if (self.compact_at and 0 < A_host <= self.compact_at
                    and A_host < S):
                A_host, S, sl, syn = self._compact_step(A_host, S, syn)
                c["S"] = S
                c["syn"] = syn
                for _k in _COMPACT_NAMES:
                    c[_k] = sl[_k]
            if A_host == 0:
                break
        self._round_sync()  # round endgame: the subsequent A_dev read-back
        a_dev = int(A_dev.cpu().item())
        # cap < cap_iters with t>=cap = a legitimate capped exit (still-active shots freeze
        # their prefix state = the live non-convergence path; iters_run already records the cap point; the
        # next round's rs_init fully resets, so activity residue has no after-effect). With cap == cap_iters
        # (full budget) the scheduling-corruption assertion applies (at full budget every shot must retire; A_dev!=0 means corrupted scheduling semantics).
        capped_exit = (t >= cap and cap < self.cap_iters)
        self.last_cap_hit = bool(a_dev != 0 and capped_exit)
        # per-wave cap-hit accounting pass-through (pure host bookkeeping, no kernel touched): on a capped exit A_dev is
        # exactly the still-active, frozen shot count; 0 when uncapped (an uncapped A_dev≠0 already raises below).
        self.last_n_cap_hit = int(a_dev) if self.last_cap_hit else 0
        if a_dev != 0 and not capped_exit:
            raise RuntimeError(
                f"lockstep loop ended but A_dev={a_dev} (t={t}, cap={cap}, "
                f"iter_cap={self.iter_cap}, cap_iters={self.cap_iters}):"
                "scheduling semantics corrupted or the mirror stayed invisible too long")
        self.last_global_iters = t
        if self._rsnap is not None:      # two-stage compaction: outputs scattered back to original row order via the row map
            return self._compact_scatter_return(S, beh, bw, nconv, legs_run,
                                                iters_run)
        return beh, bw, nconv, legs_run, iters_run

    # ------------------------------------------------------------------ #
    def _to_syn(self, dets):
        if isinstance(dets, torch.Tensor):
            syn = dets.to(device=self.device)
        else:
            syn = torch.as_tensor(np.asarray(dets), device=self.device)
        if syn.ndim == 1:
            syn = syn[None, :]
        return syn.to(torch.uint8)[:, self.order].contiguous()

    def decode_batch(self, dets, reps=1, return_eh=True):
        """Interface aligned with relay_gpu.RelayGpu.decode_batch (including the observation-projection timing convention).

        return_eh (convenience batch, default True = zero change to the live convention): when False,
        skip the eh host-return triple (eh.contiguous() device-side transpose copy + blocking D2H +
        numpy astype, 30.5MB×3 at S=512) and set eh=None in the returned dict -- production/bench paths
        (pipeline decode off by default) skip this cost for details nobody consumes;
        predicted (S,K tiny) and the statistics still return. Timing convention: the host
        return is outside the timing window (ts only covers decode_round + observation projection
        + sync); turning it off saves batch wall-clock and queue occupancy. The contract detail path (decode_api's eh field) passes return_eh=True explicitly.
        """
        syn_u8 = self._to_syn(dets)
        S = int(syn_u8.shape[0])
        ts = []
        for _ in range(max(1, int(reps))):
            self._round_sync()  # pre-round timing baseline (device-level sync)
            t0 = time.perf_counter()
            beh, bw, nconv, legs, iters = self.decode_round(syn_u8)
            eh = beh.t()                                    # (N,S)
            pred_t = (torch.remainder(self._lo() @ eh, 2.0).t()
                      if self.A is not None else None)
            self._round_sync()  # post-round timing baseline + the tail D2H readiness bound
            ts.append(time.perf_counter() - t0)
        gs = self._graph_stats or {}
        graphs_row = dict(
            K=int(self.graph_K), captures=int(gs.get("captures", 0)),
            replays=int(gs.get("replays", 0)),
            eager_iters=int(gs.get("eager_iters", 0)),
            stale_replays=int(gs.get("stale_replays", 0)),
            launch_calls=int(gs.get("launch_calls", 0)),
            buckets=[int(b) for b in gs.get("buckets", [])],
            cache_size=len(self._graphs))
        self.last_stats = dict(
            nconv=nconv.cpu().numpy(), legs=legs.cpu().numpy(),
            iters=iters.cpu().numpy(), best_w=bw.cpu().numpy(),
            global_iters=self.last_global_iters,
            act_hist=self.hist[:self.last_global_iters].cpu().numpy(),
            switches=dict(iter_cap=int(self.iter_cap),
                          cap_iters=int(self.cap_iters),
                          compact_at=(int(self.compact_at)
                                      if self.compact_at else 0)),
            cap_hit=bool(self.last_cap_hit),
            n_cap_hit=int(self.last_n_cap_hit),
            compactions=int(self.compactions),
            graphs=graphs_row)
        out = dict(
            eh=(eh.contiguous().cpu().numpy().astype(np.uint8)
                if return_eh else None),
            predicted=(None if pred_t is None
                       else pred_t.contiguous().cpu().numpy()
                       .astype(np.uint8)),
            iters_mean=float(iters.cpu().numpy().mean()),
            iters_max=int(iters.cpu().numpy().max()),
            legs_mean=float(legs.cpu().numpy().mean()),
            ms_per_shot=float(np.median(ts) / S * 1e3),
        )
        return out
