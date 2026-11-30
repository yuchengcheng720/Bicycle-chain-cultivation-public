# -*- coding: utf-8 -*-
"""decode_api - the decode-side service interface DecodeService (route2production_gpu single route;
the production subset of the authors' GPU development code).

A **thin wrapper** over GpuPipeline: no pipeline arithmetic or convention changes; only (1) input
normalization (contract boundary: clear dtype/shape/value errors), (2) pre-return device sync, (3) a warmup entry.

  svc = DecodeService(data)                  # construct once (table/graph cache, seconds)
  svc.warmup()                               # first-batch JIT/CUDA Graph capture (timing discarded)
  out = svc.decode(dets)                     # dets (S,C)/(C,) np.bool_/uint8
  out["predicted"]        # (S,20) uint8
  out["converged"/"iterations"/"gap"/"g_eff"/"q_balanced"/"decode_ok"/"gap_aug"/
      "g_eff_aug"]        # (S,) isomorphic to the production ROW_FIELDS
  torch.cuda.synchronize before returning - all fields are already host numpy.

Conventions: iterations/g_eff_aug/q_balanced use pure-GPU counters (iters_raw - nconv).
Not thread-safe (module-level native modules and graph caches in osd_gpu / relay_native); one process, one instance.

Not included in this package: final-assembly flags (the production configuration is frozen), a **pipe_kw
passthrough (relay_kw/int8/block/warps/bp_dtype/bp_mode/osd_order/schedule_dir), an iterations_override
parameter (return_eh is True only inside warmup, always False for batch decode), a decode_relay/decode_soft
cross-call overlap split, CPU smoke/CLI, and sys.path injection.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from route2production_gpu.config import defaults as D
from route2production_gpu.seam.pipeline_gpu import ROW_FIELDS, GpuPipeline

__all__ = ["DecodeService", "ROW_FIELDS"]

_NEED_KEYS = frozenset({"Hfull", "Afull", "priors_full",
                        "s0_H", "s0_A", "s0_priors", "s0_det_idx", "s0_obs_idx",
                        "s1_H", "s1_A", "s1_priors", "s1_det_idx", "s1_obs_idx"})


class DecodeService:
    """Thin GpuPipeline wrapper: a decode service constructed once and reused across batches.

    data : Path | str | NpzFile | dict - the data.npz path (or an already np.load-ed NpzFile /
        a same-key dict); when it contains a 'dets' key it doubles as the warmup sample source.
    device : "cuda" (default) | torch.device. CUDA-only.
    """

    def __init__(self, data, device="cuda"):
        if hasattr(data, "files"):                     # the NpzFile of np.load
            d = data
        elif isinstance(data, (str, Path)):
            d = np.load(Path(data), allow_pickle=True)
        elif isinstance(data, dict):
            d = data
        else:
            raise TypeError(f"data must be an npz path/NpzFile/same-key dict, got {type(data)!r}")
        have = set(d.files) if hasattr(d, "files") else set(d)
        missing = sorted(_NEED_KEYS - have)
        if missing:
            raise ValueError(f"data lacks the GpuPipeline construction keys: {missing}")
        # warmup sample source (real nonzero syndromes; a zero-syndrome batch does not trigger OSD graph capture)
        self._sample_dets = None
        if "dets" in have:
            self._sample_dets = np.asarray(d["dets"], dtype=np.bool_)
        t0 = time.perf_counter()
        self.pipeline = GpuPipeline(d, device=device)
        self.build_s = time.perf_counter() - t0
        self.build_stage_s = dict(relay=self.pipeline.build_relay_s,
                                  bp=self.pipeline.build_bp_s,
                                  osd=self.pipeline.build_osd_s)
        self.C = int(self.pipeline.n_det_full)
        self.K = int(self.pipeline.K)
        _Hfull = d["Hfull"].item()
        self.N = int(_Hfull.shape[1]) if hasattr(_Hfull, "shape") else None
        self.device = self.pipeline.dev
        self.flags_used = dict(relay_backend_used=self.pipeline.relay_backend_used,
                               bp_backend_used=self.pipeline.bp_backend_used,
                               osd_finale_applied=True, osd_async_switch=True)

    # ------------------------------------------------------------------ #
    def _normalize(self, dets):
        """Contract boundary: dtype/shape/value normalization + clear errors. Returns (S, C) contiguous
        np.bool_/np.uint8 or torch bool/uint8 (the latter passes through, no device move)."""
        C = self.C
        if isinstance(dets, torch.Tensor):
            if dets.dtype not in (torch.bool, torch.uint8):
                raise TypeError(f"dets dtype must be torch.bool/torch.uint8"
                                f" (got {dets.dtype}); on the numpy side np.bool_/np.uint8")
            t = dets[None, :] if dets.ndim == 1 else dets
            if t.ndim != 2:
                raise ValueError(f"dets must be (S,{C}) or ({C},), got shape {tuple(dets.shape)}")
            if t.shape[1] != C:
                raise ValueError(f"dets must have C={C} columns (the full-width {C} detectors, including the always-zero"
                                 f" layers <= 3; not croppable), got shape {tuple(t.shape)}")
            if t.shape[0] == 0:
                raise ValueError("empty batch: dets.shape[0]=0 is not supported (at least 1 shot)")
            if t.dtype == torch.uint8 and int(t.max().item()) > 1:
                raise ValueError("uint8 dets values must be in {0,1} (values > 1 distort under bool casting)")
            return t if t.is_contiguous() else t.contiguous()
        arr = dets if isinstance(dets, np.ndarray) else np.asarray(dets)
        if arr.dtype not in (np.bool_, np.uint8):
            raise TypeError(f"dets dtype must be np.bool_ or np.uint8 (got {arr.dtype});"
                            "for other types cast first via .astype(np.bool_) (torch side bool/uint8)")
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"dets must be (S,{C}) or ({C},), got shape {arr.shape}")
        if arr.shape[1] != C:
            raise ValueError(f"dets must have C={C} columns (the full-width {C} detectors, including the"
                             f" always-zero layers <= 3; not croppable), got shape {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("empty batch: dets.shape[0]=0 is not supported (at least 1 shot)")
        if arr.dtype == np.uint8 and int(arr.max()) > 1:
            raise ValueError("uint8 dets values must be in {0,1} (values > 1 distort under bool casting)")
        return np.ascontiguousarray(arr)

    # ------------------------------------------------------------------ #
    def decode(self, dets) -> dict:
        """Decode a whole batch: dets -> a numpy dict isomorphic to the production ROW_FIELDS (synced before return).

        dets : (S,C) or (C,) np.bool_/np.uint8 (or torch bool/uint8 of the same shape);
            S <= D.SEAM_SUB_BATCH (batching is the caller's job, seam.decode_seam).
        Returns (all host numpy): the nine ROW_FIELDS plus the detail counts eff / same / forced / aug /
            aug_raw / sector_ok / sub_ok / rescue counts / t_ms / api_wall_ms / S /
            n_cap_hit (int, this batch's Relay cap-hit frozen shots)."""
        return self._decode(dets, return_eh=False)

    def _decode(self, dets, *, return_eh: bool) -> dict:
        dets_n = self._normalize(dets)
        S = int(dets_n.shape[0])
        t0 = time.perf_counter()
        out = self.pipeline.decode(dets_n, return_eh=return_eh)
        torch.cuda.synchronize(self.device)              # contract: sync before returning
        # this batch's Relay cap-hit frozen shots, taken from relay.last_stats (host bookkeeping)
        out["n_cap_hit"] = int(self.pipeline.relay.last_stats["n_cap_hit"])
        out["api_wall_ms"] = (time.perf_counter() - t0) * 1e3
        out["S"] = S
        missing = [k for k in ROW_FIELDS if k not in out]
        if missing:                                      # should not happen (pipeline contract)
            raise RuntimeError(f"pipeline output lacks ROW_FIELDS fields: {missing}")
        return out

    # ------------------------------------------------------------------ #
    def warmup(self) -> dict:
        """First-batch warmup (Triton JIT / CUDA Graph capture; timing discarded). Samples = the first
        D.SEAM_WARMUP_SHOTS shots of the construction data's 'dets' (a zero-syndrome batch skips OSD -> no graph capture, hence real syndromes)."""
        if self._sample_dets is None:
            raise ValueError("warmup needs real syndrome samples: the construction data must contain a 'dets' key")
        dets = self._sample_dets[: min(D.SEAM_WARMUP_SHOTS, self._sample_dets.shape[0])]
        t0 = time.perf_counter()
        self._decode(dets, return_eh=True)   # the warmup uses the service default return_eh=True
        return {"warmup_s": [time.perf_counter() - t0], "shots": int(dets.shape[0])}
