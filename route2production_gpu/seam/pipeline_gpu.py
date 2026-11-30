# -*- coding: utf-8 -*-
"""End-to-end GPU decode pipeline (route2production_gpu single route;
the production subset of the authors' GPU development code).

[Pipeline and synthesis logic (= the production decode_unique decision flow, with the gpu_soft-style synthesis)]
  dets (S,C) - RelayGpu(Hfull, native lockstep) -> predicted (S,20) + per-shot
     converged/iterations (last_stats: nconv>0 = converged; iterations in the CPU-decoder convention =
     iters_raw - nconv, the pure-GPU counting convention)
  bits_s = predicted[:, obs_idx_s] - SectorBpGpu(dets, bits) -> 42 subproblems (2 sectors x
     [1 same + 10 aug (sharing M_same) + 10 forced (M_f[i])]) BP scores (nan = fail);
     fail rows -> OsdGpu.decode_groups_async(llr = the BP final posterior, syn = the subproblem augmented syndrome)
     -> good = feasible & parity recheck (M*e == syn, exact BP group-table scatter) -> score = e . logp
  synthesis (a formula-by-formula replica of gpu_soft.decode_sectors/combine_gaps):
     augv = fmax(fmax(forced, aug_same group), same + dangling)     # an aug failure does not change ok
     sector_ok = the same row ok AND all forced rows ok
     gap/gap_aug = combine_gaps(same, forced, augv)              # the production gap_aug takes augv
     eff = converged & sector_ok;g_eff_aug = where(eff, gap_aug, −inf)
           − c·log1p(iterations)^exp(c/exp = D.PIPE_AUG_ITER_PENALTY_C/_EXP)
  output ROW_FIELDS: predicted/converged/iterations/gap/g_eff/q_balanced/decode_ok/
     gap_aug/g_eff_aug + the soft-filter details same/forced/aug(=augv)/aug_raw/sector_ok.

Not included in this package: a CPU full-pipeline reference and an ldpc preload, a twin BpDecoder /
rescue_llr check path, equivalence checks / tau table / segmented baselines / power probes / smoke / CLI,
bits_override / iterations_override / group_filter check flags, Relay Triton and BP native backend
selection, runtime toggles for the OSD form (the production form is fixed inside osd_gpu), an arm exempting
unconverged shots from subproblem evaluation, a decode_relay/decode_soft cross-call overlap split, env reads,
and sys.path injection.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch

from route2production_gpu.config import defaults as D
from route2production_gpu.osd.osd_gpu import OsdGpu, sector_shapes_42
from route2production_gpu.relay.relay_gpu import RelayGpu
from route2production_gpu.sector.gpu_soft import combine_gaps
from route2production_gpu.sector.sector_bp_gpu import SectorBpGpu
from route2production_gpu.sector.sector_bpgpu import STATUS_FAIL, resolve_device
from route2production_gpu.seam.gpu_driver.cuda_graph import device_sync

__all__ = ["GpuPipeline", "ROW_FIELDS"]

ROW_FIELDS = ("predicted", "converged", "iterations", "gap", "g_eff", "q_balanced",
              "decode_ok", "gap_aug", "g_eff_aug")


def _sync(dev: torch.device):
    if dev.type == "cuda":
        device_sync()


def _penalty(iterations: np.ndarray, c: float = D.PIPE_AUG_ITER_PENALTY_C) -> np.ndarray:
    """The production iter_penalty formula: c*log1p(iterations)^0.9 (f64)."""
    return c * np.log1p(np.asarray(iterations, dtype=np.float64)) ** D.PIPE_AUG_ITER_PENALTY_EXP


# ===================================================================== #
# GPU end-to-end pipeline
# ===================================================================== #
class GpuPipeline:
    """End-to-end wrapper of RelayGpu + SectorBpGpu + OsdGpu (construct once, reuse across batches)."""

    def __init__(self, d, device="cuda"):
        self.dev = resolve_device(device)
        if self.dev.type != "cuda":
            raise RuntimeError(f"GpuPipeline supports CUDA only (dev={self.dev})")
        Hfull = sp.csr_matrix(d["Hfull"].item())
        Afull = sp.csr_matrix(d["Afull"].item())
        priors_full = np.asarray(d["priors_full"], dtype=np.float64)
        self.n_det_full = int(Hfull.shape[0])
        self.K = int(Afull.shape[0])
        self.det_idx = [np.asarray(d[f"s{s}_det_idx"], dtype=np.int64) for s in (0, 1)]
        self.obs_idx = [np.asarray(d[f"s{s}_obs_idx"], dtype=np.int64) for s in (0, 1)]
        self.relay_backend_used = "native"
        t0 = time.perf_counter()
        self.relay = RelayGpu(Hfull, priors_full, Afull, device=self.dev)
        self.build_relay_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.bp = SectorBpGpu(
            sp.csr_matrix(d["s0_H"].item()), sp.csr_matrix(d["s0_A"].item()),
            np.asarray(d["s0_priors"], dtype=np.float64),
            sp.csr_matrix(d["s1_H"].item()), sp.csr_matrix(d["s1_A"].item()),
            np.asarray(d["s1_priors"], dtype=np.float64),
            self.det_idx[0], self.det_idx[1],
            device=self.dev, dtype=D.SECTOR_BP_DTYPE)
        self.build_bp_s = time.perf_counter() - t0
        self.bp_backend_used = self.bp.bp_backend_used
        t0 = time.perf_counter()
        shapes, priors42, self.kinds42 = sector_shapes_42(d)
        self.osd = OsdGpu(shapes, priors42, order=D.OSD_ORDER, device=self.dev)
        self.build_osd_s = time.perf_counter() - t0
        self.build_s = self.build_relay_s + self.build_bp_s + self.build_osd_s
        self._cg = combine_gaps
        self._ST_FAIL = STATUS_FAIL
        self._k = int(self.bp.specs[0].k)
        self._dang = [torch.from_numpy(np.asarray(self.bp.specs[s].dangling,
                                                  dtype=np.float64)).to(self.dev)
                      for s in (0, 1)]

    # ------------------------------------------------------------------ #
    def _osd_rescue(self, gate_store, B: int):
        """BP fail rows -> OsdGpu batch rescue; rewrites the group scores/ok in place (device side). Returns a counts dict.

        One whole-batch pipeline pass through _osd_rescue_async_decode first (CPU-parallel-GPU overlap only holds across
        whole groups); the per-group results are consumed per group."""
        dev = self.dev
        n_fail = n_good = 0
        per_group = []
        async_res = self._osd_rescue_async_decode(gate_store)
        for s in range(2):
            k = self._k
            gs, gf = gate_store[s]
            jobs = [((s, "same", None), gs, s * 21 + 0, self.bp.runner.groups[s][0])]
            jobs += [((s, "forced", i), gf[i], s * 21 + 11 + i,
                      self.bp.runner.groups[s][1 + i]) for i in range(k)]
            for key, g, sid, grp in jobs:
                fail_np = g["status"] == self._ST_FAIL        # (R,) numpy int8
                n_fail_g = int(fail_np.sum())
                per_group.append({"key": list(key), "fail_rows": n_fail_g})
                if n_fail_g == 0:
                    continue
                fail = torch.from_numpy(fail_np).to(dev)
                syn = g["syn"][fail]                          # (F,C') u8
                res = async_res[key]
                e = res["decoding"].to(dev)                   # (F,N) bool
                # Parity recheck M*e == syn (BP group-table erow/edge_bit scatter, exact; GroupState
                # .parity_ok uses the same formula). Note the second expand dim must be explicit F (the
                # source dim1 size = 1; expand(-1) would keep 1 -> only column 0 gets scattered)
                F = int(e.shape[0])
                src = e.t().contiguous().index_select(0, grp.edge_bit).to(torch.int32)
                par = torch.zeros(grp.C, F, dtype=torch.int32, device=dev)
                par.scatter_add_(0, grp.erow.unsqueeze(1).expand(grp.E, F), src)
                rep = ((par & 1) == (syn.to(torch.int32) & 1).t()).all(0)
                good = res["feasible"].to(dev) & rep          # (F,)
                sc = grp.logp64 @ e.t().to(torch.float64)     # e . logp (production convention)
                sc = torch.where(good, sc, torch.full_like(sc, float("nan")))
                g["scores"][fail] = sc
                g["ok"][fail] = good
                n_fail += n_fail_g
                n_good += int(good.sum().item())
        return {"n_bp_fail_rows": n_fail, "n_osd_good": n_good,
                "n_still_fail": n_fail - n_good, "per_group": per_group}

    def _osd_rescue_async_decode(self, gate_store):
        """Batched prefetch: collect all groups in one enumeration order (fail rows non-empty) -> OsdGpu.decode_groups_async
        as one whole-batch pipeline (host finish of (i-1) overlaps graph replay of (i)) -> {key: res}. The group enumeration/fail
        mask matches _osd_rescue verbatim; the OSD input llr = the GPU BP final posterior."""
        dev = self.dev
        keys, payload = [], []
        for s in range(2):
            k = self._k
            gs, gf = gate_store[s]
            jobs = [((s, "same", None), gs, s * 21 + 0, self.bp.runner.groups[s][0])]
            jobs += [((s, "forced", i), gf[i], s * 21 + 11 + i,
                      self.bp.runner.groups[s][1 + i]) for i in range(k)]
            for key, g, sid, grp in jobs:
                fail_np = g["status"] == self._ST_FAIL
                if int(fail_np.sum()) == 0:
                    continue
                fail = torch.from_numpy(fail_np).to(dev)
                keys.append(key)
                payload.append((sid, g["llr"][fail], g["syn"][fail]))
        if not payload:
            return {}
        res_list = self.osd.decode_groups_async(payload)
        return dict(zip(keys, res_list))

    # ------------------------------------------------------------------ #
    def _soft_stage(self, dets, bits0, bits1):
        """Soft-filter stage: SectorBpGpu over all 42 subproblems + OSD rescue + the production synthesis (device-side assembly).

        The four stage-boundary _sync(dev) calls are pure wall-clock accounting (all output values are D2H-ready via the .cpu() blocks below).
        Production path detail=False: the group dict keeps only llr/syn/scores/ok/status."""
        dev = self.dev
        B = int(np.asarray(dets).shape[0]) if not torch.is_tensor(dets) \
            else int(dets.shape[0])
        k = self._k
        _sync(dev)
        t0 = time.perf_counter()
        bp_out = self.bp.decode_batch(dets, bits0, bits1, detail=False)
        _sync(dev)
        t_bp = time.perf_counter() - t0
        gate_store = bp_out["gate_store"]

        t0 = time.perf_counter()
        rescue = self._osd_rescue(gate_store, B)
        _sync(dev)
        t_osd = time.perf_counter() - t0

        t0 = time.perf_counter()
        same = torch.zeros(B, 2, dtype=torch.float64, device=dev)
        aug_raw = torch.zeros(B, 2, k, dtype=torch.float64, device=dev)
        forced = torch.zeros(B, 2, k, dtype=torch.float64, device=dev)
        augv = torch.zeros(B, 2, k, dtype=torch.float64, device=dev)
        same_ok = torch.ones(B, dtype=torch.bool, device=dev)
        sub_ok = {"same": torch.zeros(B, 2, dtype=torch.bool, device=dev),
                  "aug": torch.zeros(B, 2, k, dtype=torch.bool, device=dev),
                  "forced": torch.zeros(B, 2, k, dtype=torch.bool, device=dev)}
        for s in range(2):
            gs, gf = gate_store[s]
            same[:, s] = gs["scores"][:B]
            aug_raw[:, s, :] = gs["scores"][B:].reshape(B, k)
            sub_ok["same"][:, s] = gs["ok"][:B]
            sub_ok["aug"][:, s, :] = gs["ok"][B:].reshape(B, k)
            for i in range(k):
                forced[:, s, i] = gf[i]["scores"]
                sub_ok["forced"][:, s, i] = gf[i]["ok"]
            same_ok &= gs["ok"][:B]                    # an aug failure does not change ok (gpu_soft L103)
            for i in range(k):
                same_ok &= gf[i]["ok"]
            # augv = fmax(fmax(forced, aug_same group), same + dangling) (gpu_soft L113)
            augv[:, s, :] = torch.fmax(
                torch.fmax(forced[:, s, :], aug_raw[:, s, :]),
                same[:, s].unsqueeze(1) + self._dang[s].unsqueeze(0))
        gap, gap_aug = self._cg(same, forced, augv)    # the production gap_aug takes augv
        host = dict(
            same=same.cpu().numpy(), forced=forced.cpu().numpy(),
            aug=augv.cpu().numpy(), aug_raw=aug_raw.cpu().numpy(),
            sector_ok=same_ok.cpu().numpy(), gap=gap.cpu().numpy(),
            gap_aug=gap_aug.cpu().numpy(),
            sub_ok={kk: vv.cpu().numpy() for kk, vv in sub_ok.items()})
        _sync(dev)
        t_synth = time.perf_counter() - t0
        host["t_ms"] = {"bp": t_bp * 1e3, "osd": t_osd * 1e3, "synth": t_synth * 1e3}
        host["rescue"] = rescue
        host["bp_n_sync"] = int(bp_out["n_sync"])
        host["B"] = B
        return host

    # ------------------------------------------------------------------ #
    def decode(self, dets, *, return_eh=False):
        """End to end: Relay -> soft filter (BP+OSD+synthesis) -> ROW_FIELDS (production conventions).

        return_eh=False (the production batch convention): the Relay stage does not return eh (neither the
        pipeline internals nor ROW_FIELDS consume it; predicted already comes from the GPU-side observable
        projection); True is only for DecodeService.warmup (the warmup uses the service default return_eh=True). iterations = the pure-GPU counting convention (iters_raw - nconv)."""
        dev = self.dev
        t_e2e0 = time.perf_counter()
        _sync(dev)
        t0 = time.perf_counter()
        r = self.relay.decode_batch(dets, reps=1, return_eh=return_eh)
        st = self.relay.last_stats
        _sync(dev)
        t_relay = time.perf_counter() - t0
        predicted = r["predicted"]
        nconv = np.asarray(st["nconv"], dtype=np.int64)
        iters_raw = np.asarray(st["iters"], dtype=np.int64)
        converged = nconv > 0
        # iterations = raw - converged-leg count (the convention of the CPU fast Relay backend)
        iterations = np.maximum(iters_raw - nconv, 0)
        relay_kernel_ms = r["ms_per_shot"]
        bits0 = np.ascontiguousarray(predicted[:, self.obs_idx[0]], dtype=np.uint8)
        bits1 = np.ascontiguousarray(predicted[:, self.obs_idx[1]], dtype=np.uint8)
        soft = self._soft_stage(dets, bits0, bits1)
        # ---- production combination (g_eff_aug = eff ? gap_aug : -inf - penalty) ----
        eff = converged & soft["sector_ok"]
        gap, gap_aug = soft["gap"], soft["gap_aug"]
        g_eff = np.where(eff, gap, -np.inf)
        q_bal = g_eff - _penalty(iterations)
        g_eff_aug = np.where(eff, gap_aug, -np.inf) - _penalty(iterations)
        t_e2e = time.perf_counter() - t_e2e0
        out = dict(soft)
        out.update(dict(
            predicted=predicted, eh=r["eh"], converged=converged, iterations=iterations,
            g_eff=g_eff, q_balanced=q_bal, g_eff_aug=g_eff_aug,
            decode_ok=soft["sector_ok"], eff=eff,
            relay_kernel_ms_per_shot=relay_kernel_ms))
        out["t_ms"] = dict(relay=t_relay * 1e3, **soft["t_ms"], e2e=t_e2e * 1e3)
        return out
