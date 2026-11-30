# -*- coding: utf-8 -*-
"""GPU batch-decode backend of the decode-seam contract v1 (route2production_gpu single route;
the production subset of the authors' GPU development code).

Contract (the version constant handshakes with config.driver.SEAM_DECODE_VERSION):
- input decode_batch(dets): (B, 1103) uint8 C-contiguous full rows (including the always-zero rows of layers <= 3),
  values in {0,1}; 0 <= B <= D.SEAM_MAX_ROWS; B=0 is legal (all outputs shaped (0, .) empty arrays, no error);
- output dict: predicted (B,20) uint8 **absolute frame column order (z half first, x half second, not the injection order)**;
  converged/decode_ok (B,) bool;iterations (B,) int32;
  gap/g_eff/gap_aug/g_eff_aug/q_balanced (B,) float64; row order = input order;
- whole batch in, whole batch out, no cross-batch state; same input -> same output;
- per-shot failure (converged/decode_ok=False) is a legal output; shape/dtype/version mismatch =
  loud exception; silent fallback and silent row dropping are forbidden;
- version handshake: handshake() -> {"seam_decode": 1, ...}.

The constructor reads no check records from assets/relay_out/ and does not cross-check
package_code_sha; the code fingerprint is kept only as a diagnostic record. Acceptance is
the bitwise replay check against the production ledger.

Implementation notes:
- the native modules (ge_micro_native -> osd_gpu._GE_NATIVE_MOD; relay_sched_native ->
  relay_native._MOD) are built via seam.gpu_driver.native_build.load_extension and injected;
- internally split into sub-batches of D.SEAM_SUB_BATCH (=512) and concatenated back; behavior is independent of the batching;
- sub-batch decode does not return eh (the SEAM nine fields exclude eh);
- cap-hit counting: the returned dict still holds only the nine OUT_FIELDS (contract unchanged);
  the sum of this call's sub-batch Relay cap-hit frozen shots is kept in ``self.last_n_cap_hit`` and accumulated in ``self.n_cap_hit``.
  The caller must read it on the same thread, right after decode_batch (bench's decode thread T does exactly that);
- the relay seed never enters the GPU path (the gamma table is fixed, D.RELAY_GAMMA_SEED, bitwise deterministic
  across reruns; the production relay_fast seeds by symptom - a declared difference); iterations are the pure-GPU counting convention, stored int32.

Not included in this package: path environment variables and a dual source resolution, an ldpc
preload (the production decode stack does not import ldpc), a Windows branch and a
TORCH_CUDA_ARCH_LIST default (the arch comes from native_build's gencode constant),
difficulty-sorted batch order, a cross-call overlap pump, and constructor parameters for
exp / sub_batch / warmup / data_name (always the production defaults).
"""
from __future__ import annotations

import json

import numpy as np

from route2production_gpu.config import defaults as D
from route2production_gpu.config.driver import relay_asset

__all__ = ["SEAM_DECODE_VERSION", "OUT_FIELDS", "SeamDecodeError", "GpuDecodeBackend"]

#: Backend-side SEAM version (compared with config.driver.SEAM_DECODE_VERSION on the pipeline side; mismatch = reject).
SEAM_DECODE_VERSION = D.SEAM_BACKEND_VERSION

#: Contract output field set (predicted row width D.SEAM_N_OBS=20).
OUT_FIELDS = ("predicted", "converged", "decode_ok", "iterations",
              "gap", "g_eff", "gap_aug", "g_eff_aug", "q_balanced")


class SeamDecodeError(RuntimeError):
    """SEAM contract mismatch (version/shape/dtype/fingerprint) - loud failure, no silent fallback."""


def _bootstrap_natives() -> None:
    """Build and inject the two decode native extensions (skip if already injected). Failures raise as usual."""
    import torch  # noqa: F401,PLC0415  trigger torch/cuda initialization first (same order as the source)

    from route2production_gpu.osd import osd_gpu  # noqa: PLC0415
    from route2production_gpu.relay import relay_native  # noqa: PLC0415
    from route2production_gpu.seam.gpu_driver.native_build import load_extension  # noqa: PLC0415

    if osd_gpu._GE_NATIVE_MOD is None:
        osd_gpu._GE_NATIVE_MOD = load_extension("ge_micro_native")
        print("[decode_seam] native bootstrap: ge_micro_native -> osd_gpu._GE_NATIVE_MOD", flush=True)
    if relay_native._MOD is None:
        relay_native._MOD = load_extension("relay_sched_native")
        print("[decode_seam] native bootstrap: relay_sched_native -> relay_native._MOD", flush=True)


class GpuDecodeBackend:
    """SEAM_DECODE v1 L0 backend: spawn (construct + handshake) once; decode_batch moves whole batches.

    dem_sha256 : the DEM fingerprint of the production bundle; must equal ``dem_lprime_sha256``
        in the meta.json burned into data.npz (changing the code table requires regenerating data.npz and rebuilding the service)."""

    def __init__(self, *, dem_sha256: str):
        # ---- package code fingerprint (diagnostic record only) ----
        from route2production_gpu.campaign.identity import package_code_sha  # noqa: PLC0415

        self.code_sha = package_code_sha()

        # ---- fingerprint reconciliation (the code table is burned into data.npz) ----
        data_path = relay_asset("data.npz")
        meta_path = relay_asset("meta.json")
        if not data_path.is_file() or not meta_path.is_file():
            raise SeamDecodeError(f"missing {data_path} / {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.meta = meta
        got = meta.get("dem_lprime_sha256")
        if not dem_sha256 or got != dem_sha256:
            raise SeamDecodeError(
                f"data.npz burned DEM fingerprint mismatch: meta {got} != production bundle {dem_sha256}"
                "(changing the code table requires regenerating data.npz and rebuilding the service)")

        # ---- native modules + service construction ----
        _bootstrap_natives()
        from route2production_gpu.seam.decode_api import DecodeService  # noqa: PLC0415
        try:
            self.svc = DecodeService(str(data_path))
        except Exception as e:  # noqa: BLE001
            raise SeamDecodeError(f"DecodeService construction failed: {type(e).__name__}: {e}") from e
        if int(self.svc.C) != D.NSYN or int(self.svc.K) != D.SEAM_N_OBS:
            raise SeamDecodeError(f"service dimensions C={self.svc.C} K={self.svc.K}"
                                  f"(expected {D.NSYN}/{D.SEAM_N_OBS})")
        self.sub_batch = int(D.SEAM_SUB_BATCH)
        self.build_s = float(self.svc.build_s)
        self.svc.warmup()
        self.calls = 0
        self.rows = 0
        self.sub_batches = 0
        self.n_cap_hit = 0          # accumulated (all decode_batch calls, warmup excluded)
        self.last_n_cap_hit = 0     # cap-hit shots of the most recent decode_batch

    # ---- version handshake ----
    def handshake(self) -> dict:
        return {"seam_decode": SEAM_DECODE_VERSION,
                "backend": "route2production_gpu DecodeService",
                "flags": dict(self.svc.flags_used),
                "data_dem_sha256": self.meta.get("dem_lprime_sha256"),
                "algo_sha": self.code_sha,
                "sub_batch": self.sub_batch,
                "build_s": round(self.build_s, 2)}

    # ---- batch entry ----
    def decode_batch(self, dets) -> dict:
        a = np.asarray(dets)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2 or a.shape[1] != D.NSYN:
            raise SeamDecodeError(f"dets shape {a.shape} != (B, {D.NSYN})")
        if a.dtype not in (np.uint8, np.bool_):
            raise SeamDecodeError(f"dets dtype {a.dtype}≠uint8/bool")
        if a.dtype == np.uint8 and a.size and int(a.max()) > 1:
            raise SeamDecodeError("dets values outside {0,1}")
        if a.shape[0] > D.SEAM_MAX_ROWS:
            raise SeamDecodeError(f"B={a.shape[0]} exceeds the numeric bound {D.SEAM_MAX_ROWS}")
        b = np.ascontiguousarray(a, dtype=np.uint8)
        out = {k: [] for k in OUT_FIELDS}
        n_cap = 0
        for lo in range(0, b.shape[0], self.sub_batch):
            sub = b[lo:lo + self.sub_batch]
            r = self.svc.decode(sub)
            nc = int(r["n_cap_hit"])
            if nc < 0 or nc > sub.shape[0]:
                raise SeamDecodeError(f"n_cap_hit={nc} out of range (sub-batch {sub.shape[0]} rows)")
            n_cap += nc
            out["predicted"].append(np.asarray(r["predicted"], np.uint8))
            out["converged"].append(np.asarray(r["converged"], bool))
            out["decode_ok"].append(np.asarray(r["decode_ok"], bool))
            out["iterations"].append(np.asarray(r["iterations"], np.int32))
            for k in ("gap", "g_eff", "gap_aug", "g_eff_aug", "q_balanced"):
                out[k].append(np.asarray(r[k], np.float64))
            self.sub_batches += 1
        res = {k: (np.concatenate(v, axis=0) if v else
                   np.zeros((0,) + ((D.SEAM_N_OBS,) if k == "predicted" else ()),  # B=0 legal empty batch
                            dtype=np.uint8 if k == "predicted" else
                            np.int32 if k == "iterations" else
                            bool if k in ("converged", "decode_ok") else np.float64))
               for k, v in out.items()}
        if res["predicted"].shape[0] != b.shape[0]:
            raise SeamDecodeError(f"row count mismatch {res['predicted'].shape[0]} != {b.shape[0]} (row dropping forbidden)")
        self.calls += 1
        self.rows += b.shape[0]
        self.last_n_cap_hit = n_cap
        self.n_cap_hit += n_cap
        return res
