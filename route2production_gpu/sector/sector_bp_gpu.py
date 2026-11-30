# -*- coding: utf-8 -*-
"""Soft-screen 42-subproblem BP module: a reusable wrapper around sector_bpgpu.SectorBpGpuRunner
(construct once, reuse across batches) (route2production_gpu single-route;
the production subset of the authors' GPU development code).

[What this is] A thin wrapper doing exactly two things:
  1) input normalization: dets (B, n_det) (numpy bool / torch tensor, any device) → the internal
     syn_s = dets[:, det_idx_s] gathered onto the device; bits* (B, k) likewise;
  2) output alignment: a decision-level mirror of gpu_soft.decode_sectors (same/forced/aug/augv/
     sector_ok + combine_gaps' gap/gap_aug); the per-subproblem details align with the BP-section
     front conventions of gpu_soft _decode_group (scores nan=fail / ok = zero|conv), plus the soft
     outputs (llr) the downstream OSD consumes and the group syndrome rows (syn).

[Interface]
  SectorBpGpu(H0, A0, priors0, H1, A1, priors1, det_idx0, det_idx1, *,
              device="cuda", dtype="float32", block_s=256, chunk_rows=1024,
              wave=None, max_iter=10)
      The 42 subproblem tables = 2 sectors × (M_same = vstack(H,A) + k M_f[i] = vstack(H,A_i)),
      cached globally by matrix hash (sector_bpgpu._TABLES). Scheduling is always lockstep (in-batch
      early stop = the vendor-ldpc per-iteration early-stop semantics); the runner is always the Triton SectorBpGpuRunner.
  SectorBpGpu.from_data_npz(data_npz, **kw)
  .decode_batch(dets, bits0, bits1, *, detail=True) -> dict

[decode_batch return dict] (decision level = CPU tensors; per-subproblem details = device tensors)
  same (B,2) f64 / forced (B,2,k) / aug (B,2,k) / augv (B,2,k) f64
      BP-section scores: zero→0, conv→e·logp, fail→nan (left for the downstream OSD to patch);
      augv = fmax(fmax(forced, aug), same + dangling) (same as gpu_soft).
  gap (B,) / gap_aug (B,) f64     combine_gaps (gpu_soft) conventions.
  sector_ok_bp (B,) bool / bp_conv_all (B,) bool
  gate_store = [ (same-group dict, [forced-group dicts × k]) × 2 sectors ]; detail=False (production)
      keeps only scores/ok/status/syn/llr per group; detail=True additionally carries zero/conv/iters/e/
      eh_final/post/decoding plus the same-group scores_same/scores_aug.
      same-group row layout: rows [0,B) = each shot's same; row B + j*k + i = shot j's aug_i.
  sector_syn / sector_bits / B / k / mode / dtype / max_iter / wave / n_launch / n_sync /
  n_sync_detail_cpu (always 0: the runner merges status into flat and delivers it in one D2H).

Not included in this package: native / graph / graph2 backends and their record loading, a BP
message-encoding switch and its check record, a keep_e hand-off switch (keep_e is always True), a skip of the
subproblems of un-converged shots, fixed scheduling, CPU mirror kernels, check/smoke/CLI entry points, and sys.path injection.
"""
from __future__ import annotations

import numpy as np
import torch

from route2production_gpu.sector.gpu_soft import combine_gaps
from route2production_gpu.sector.sector_bpgpu import (
    DTYPES, MAX_ITER, SectorBpGpuRunner, SectorSpec, build_group_syndromes,
    resolve_device,
)

__all__ = ["SectorBpGpu"]

#: production scheduling mode "lockstep" (the only mode)
MODE = "lockstep"


def _to_u8_dev(x, dev: torch.device) -> torch.Tensor:
    """numpy bool/uint8 or torch tensor (any device) → contiguous uint8 on dev."""
    t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))
    if t.dtype != torch.uint8:
        t = t.to(torch.uint8)
    if t.device != dev:
        t = t.to(dev)
    return t.contiguous()


class SectorBpGpu:
    """Soft-screen 42-subproblem BP module (wrapping sector_bpgpu.SectorBpGpuRunner). See the module header for the interface."""

    def __init__(self, H0, A0, priors0, H1, A1, priors1,
                 det_idx0, det_idx1, *, device="cuda", dtype="float32",
                 block_s=256, chunk_rows=1024, wave=None, max_iter=MAX_ITER):
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
        self.mode, self.dtype, self.max_iter = MODE, dtype, int(max_iter)
        self.bp_backend_used = "triton"
        self.specs = [SectorSpec(H0, A0, priors0), SectorSpec(H1, A1, priors1)]
        self.dev = resolve_device(device)
        self.det_idx = []
        for s, di in enumerate((det_idx0, det_idx1)):
            t = torch.as_tensor(np.asarray(di), dtype=torch.long)
            if t.dim() != 1 or t.numel() != self.specs[s].m:
                raise ValueError(f"det_idx{s} must be 1-D with length m={self.specs[s].m},"
                                 f"got shape {tuple(t.shape)}")
            self.det_idx.append(t.to(self.dev))
        self.runner = SectorBpGpuRunner(
            self.specs, device=self.dev, dtype=dtype, block_s=block_s,
            chunk_rows=chunk_rows, wave=wave, max_iter=max_iter)
        self.last_n_launch = None
        self.last_n_sync = None

    @classmethod
    def from_data_npz(cls, data_npz, **kw) -> "SectorBpGpu":
        """One-step construction from the data.npz layout (data_npz = path or an already-np.load'ed NpzFile)."""
        d = np.load(data_npz, allow_pickle=True) if not hasattr(data_npz, "files") else data_npz
        return cls(d["s0_H"].item(), d["s0_A"].item(), d["s0_priors"],
                   d["s1_H"].item(), d["s1_A"].item(), d["s1_priors"],
                   d["s0_det_idx"], d["s1_det_idx"], **kw)

    # ---------------- decode entry ---------------- #
    def decode_batch(self, dets, bits0, bits1, *, detail=True) -> dict:
        """dets (B, n_det) (numpy bool / torch tensor, any device) → the return dict in the module header.
        bits0/bits1 (B, k) = Relay logical bits (sector order; real data = predicted[:, s_obs_idx]).
        detail=False = the slimmed production path (group dicts keep only llr/syn/scores/ok/status).
        The runner always uses keep_e=True (source env BP_KEEP_E_DETAIL zero-env value "1")."""
        mode = self.mode
        dev = self.dev
        dets_t = _to_u8_dev(dets, dev)
        if dets_t.dim() != 2:
            raise ValueError(f"dets must be 2-D (B, n_det), got {tuple(dets_t.shape)}")
        B = dets_t.shape[0]
        if B == 0:
            raise ValueError("empty batch (dets.shape[0] == 0) not supported")
        syn, bits = [], []
        for s, b in enumerate((bits0, bits1)):
            syn.append(dets_t.index_select(1, self.det_idx[s]))
            bt = _to_u8_dev(b, dev)
            if tuple(bt.shape) != (B, self.specs[s].k):
                raise ValueError(f"bits{s} shape must be {(B, self.specs[s].k)},"
                                 f"got {tuple(bt.shape)}")
            bits.append(bt)
        keep_e = True
        host = self.runner.decode_batch(syn[0], bits[0], syn[1], bits[1],
                                        mode, keep_e=keep_e)
        gate_status = host["gate_status"]
        n_detail_cpu = 0
        gate_store = []
        gi = 0
        for s in range(2):
            res_same, res_f = host["gate_store"][s]
            k = self.specs[s].k
            grp, synf = build_group_syndromes(syn[s], bits[s])
            gate_store.append(
                (self._enrich(res_same, grp, B, k, True, gate_status[gi], detail),
                 [self._enrich(res_f[i], synf[i], B, k, False,
                               gate_status[gi + 1 + i], detail)
                  for i in range(k)]))
            gi += 1 + k
        gap, gap_aug = combine_gaps(host["same"], host["forced"], host["aug"])
        self.last_n_launch = host["n_launch"]
        self.last_n_sync = host["n_sync"]
        return {
            "same": host["same"], "forced": host["forced"],
            "aug": host["aug"], "augv": host["augv"],
            "gap": gap, "gap_aug": gap_aug,
            "sector_ok_bp": host["sector_ok_bp"], "bp_conv_all": host["bp_conv_all"],
            "gate_store": gate_store,
            "sector_syn": syn, "sector_bits": bits,
            "B": B, "k": [self.specs[0].k, self.specs[1].k],
            "mode": mode, "dtype": self.dtype, "max_iter": self.max_iter,
            "wave": self.runner.wave,
            "n_launch": host["n_launch"], "n_sync": host["n_sync"],
            "n_sync_detail_cpu": n_detail_cpu,
        }

    @staticmethod
    def _enrich(res: dict, syn_rows: torch.Tensor, B: int, k: int, is_same: bool,
                status_np: np.ndarray, detail: bool = True) -> dict:
        """Runner group results + status/syn/llr (/decoding, details) aligned to the _decode_group
        downstream conventions. detail=False production slimming = group dicts keep only llr/syn/scores/ok/status."""
        if not detail:
            return {"scores": res["scores"], "ok": res["ok"],
                    "status": status_np, "syn": syn_rows,
                    "llr": res["post"].t().contiguous()}
        g = dict(res)                                   # scores/ok/zero/conv/iters/e/eh_final/post
        g["status"] = status_np
        g["syn"] = syn_rows                             # (R, m') u8
        g["decoding"] = res["e"].t().contiguous()       # (R, N) row-major (gpu_bposd layout)
        g["llr"] = res["post"].t().contiguous()         # (R, N) soft output (fail rows = OSD input)
        if is_same:
            g["scores_same"] = res["scores"][:B]
            g["scores_aug"] = res["scores"][B:].reshape(B, k)
        return g
