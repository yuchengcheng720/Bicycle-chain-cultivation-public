# -*- coding: utf-8 -*-
"""In-process execution bodies of PASS1 / EVAL.

PASS1 / EVAL run in a single process with in-memory transfer (the npz/slot payload layout of a torch
subprocess protocol is kept as the dict layout), so:

- PASS1 / EVAL are direct method calls returning arrays;
  the returned dict keys match the protocol's npz/slot payloads in name and shape (``actions/n_fires/syndrome/sector/accept``;
  ``final/agg_dev/names``), with bitwise-identical values.
- warmup: ``K.run(1, 0, 256)`` + ``S.run(zeros(13*5*256), 256)``;
  settlement never goes through a CUDA graph (``Settle.run`` has no graph parameter).
- engine program prefetch: find the largest ``*.program.pkl`` under the engine cache root
  (``engine_cache.cache_root()``) and read it once into the page cache; skip when absent (pure performance, no effect on results).
- schedule goes through ``load_schedule_cached(assets/relay_out/schedule.npz)``.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import torch

from route2production_gpu.config import defaults as D
from route2production_gpu.config.driver import relay_asset
from route2production_gpu.seam.gpu_driver import engine_cache
from route2production_gpu.seam.gpu_driver.engine_cache import load_schedule_cached
from route2production_gpu.seam.gpu_driver.nvrtc_engine import evaluate_batch_nvrtc
from route2production_gpu.seam.gpu_driver.schedule_io import snapshots_from_data
from route2production_gpu.seam.gpu_driver.twopass_gpu import (Pass1V2, Settle, load_pass3_tables,
                                                              pass1v2_host, settle_host)


class InprocEngine:
    """Resident GPU execution bodies: the PASS1 light kernel (+ first-chunk background host differential) and EVAL (13 queries + device settlement)."""

    def __init__(self, graphs: bool = D.CUDA_GRAPHS):
        """graphs: replay CUDA graphs for PASS1 and EVAL (default: the frozen CUDA_GRAPHS constant;
        the bench passes config.driver.cuda_graphs_enabled(runtime_env())). Bitwise-neutral."""
        t0 = time.perf_counter()
        self.graphs = bool(graphs)
        self.T = load_pass3_tables()
        self.K = Pass1V2(self.T)
        self.S = Settle()
        self.K.run(1, 0, 256)                     # warm-up (same as the source CHILD_CODE)
        _w = torch.zeros(13 * 5 * 256, dtype=torch.int64, device="cuda")
        self.S.run(_w, 256)
        torch.cuda.reset_peak_memory_stats()
        self.sched = None
        self.warmup_s = time.perf_counter() - t0
        # engine program prefetch: a daemon thread warms the page cache in the background, no join; performance only, failures never affect results
        threading.Thread(target=self._prefetch_program, daemon=True).start()

    @staticmethod
    def _prefetch_program() -> None:
        try:
            pkls = list(engine_cache.cache_root().glob("*.program.pkl"))
            if pkls:
                p = max(pkls, key=lambda f: f.stat().st_size)
                with open(p, "rb") as f:
                    f.read()
        except OSError:
            pass

    @staticmethod
    def _mem_mb():
        mem = [round(torch.cuda.memory_allocated() / 2**20, 1),
               round(torch.cuda.max_memory_allocated() / 2**20, 1),
               round(torch.cuda.max_memory_reserved() / 2**20, 1)]
        torch.cuda.reset_peak_memory_stats()
        return mem

    # ---------------------------------------------------------------- PASS1
    def pass1(self, seed: int, gid0: int, n: int, diff: bool) -> tuple[dict, dict, dict | None]:
        """-> (p1 array dict, rep, host-differential box or None).

        With diff=True (the chunk with gid0 == 0) a background daemon thread computes the host mirror and compares bitwise;
        the outcome goes into the box {done: Event, mismatch, err}; the caller polls at the top of the chunk loop and joins at the end for the final verdict (a hard gate, never diluted).
        """
        t0 = time.perf_counter()
        r = self.K.run(seed, gid0, n, graph=self.graphs)
        t_k = time.perf_counter() - t0
        rep = {"kernel_s": t_k, "mem_mb": self._mem_mb()}
        box = None
        if diff:
            box = {"done": threading.Event(), "mismatch": None, "err": None}

            def _host_diff():
                try:
                    gids = np.arange(gid0, gid0 + n, dtype=np.uint64)
                    # block size min(n,16384): rerun the mt19937 time-dimension loop per block; bigger blocks = fewer GIL round trips;
                    # shots inside a block are independent, so the block size does not change the result
                    h = pass1v2_host(seed, gids, self.T, chunk=min(n, 16384))
                    box["mismatch"] = [k for k in ("actions", "n_fires", "syndrome", "sector", "accept")
                                       if not np.array_equal(h[k], r[k])]
                except Exception as e:  # noqa: BLE001  goes into the box; the main thread raises it loudly at the final verdict
                    box["err"] = repr(e)
                finally:
                    box["done"].set()

            threading.Thread(target=_host_diff, daemon=True).start()
        p1 = {"actions": r["actions"], "n_fires": r["n_fires"], "syndrome": r["syndrome"],
              "sector": r["sector"], "accept": r["accept"]}
        return p1, rep, box

    # ---------------------------------------------------------------- EVAL
    def eval(self, payload: dict) -> tuple[dict, dict]:
        """Stream payload dict (pass-3 stream arrays + __meta__) -> (eval array dict, rep)."""
        if self.sched is None:
            self.sched, _ = load_schedule_cached(relay_asset(D.ASSET_SCHEDULE))
        t0 = time.perf_counter()
        shots, observed, data = snapshots_from_data(payload)
        n = len(shots)
        prep_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        tim = {}
        res = evaluate_batch_nvrtc(self.sched, shots, timings=tim, return_raw=True,
                                   graph=self.graphs)
        raw = res["raw"]
        raw_scal = raw["scalars"]
        fid_shift = int(self.sched.traced_count)
        lists = [res["acceptance"], res["target_success"]] + res["moments"] + [res["history"]]
        # F2 assembly vectorization: the c/power of 13 x n Scalars filled from two fromiter batches cast straight to int64 (pure movement, bitwise equivalent)
        c_all = np.fromiter((x for lst in lists for v in lst for x in v.c),
                            np.int64, count=13 * n * 4).reshape(13, n, 4)
        p_all = np.fromiter((v.power for lst in lists for v in lst),
                            np.int64, count=13 * n).reshape(13, n)
        final = np.zeros((13, 5, n), np.int64)
        final[:, :4, :] = c_all.transpose(0, 2, 1)
        final[:, 4, :] = p_all
        expect = raw_scal.copy()
        expect[1, 4, :] += fid_shift
        diff_lane = (final != expect).any(axis=(0, 1))
        outs_t = raw["outs_tensors"][0]
        if int(diff_lane.sum()):
            idx = np.nonzero(diff_lane)[0]
            v = outs_t.view(13, 5, n)
            v[:, :, torch.from_numpy(idx).to("cuda")] = torch.from_numpy(final[:, :, idx]).to("cuda")
        eval_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        s_dev = self.S.run(outs_t, n, fid_shift=fid_shift)     # settlement never uses the graph (D.SETTLE_GRAPH=False)
        t_settle = time.perf_counter() - t0
        t0 = time.perf_counter()
        s_host = settle_host(final, n, fid_shift)
        host_mirror_s = time.perf_counter() - t0
        mem_mb = self._mem_mb()
        mism = []
        for name in s_dev["names"]:
            for col in range(3):
                if s_dev["agg"][name][col] != s_host["agg"][name][col]:
                    mism.append(f"{name}.{col}")
        rep = {"n": n, "timings": tim, "mem_mb": mem_mb, "prep_s": round(prep_s, 4),
               "eval_s": round(eval_s, 4), "settle_s": round(t_settle, 4),
               "host_mirror_s": round(host_mirror_s, 4),
               "settle_kernel_s": s_dev["kernel_seconds"],
               "settle_diff_mismatch": mism, "flag": s_dev["flag"],
               "skipped": s_dev["skipped_hist0"], "replaced_lanes": int(diff_lane.sum()),
               "fid_shift": fid_shift}
        t0 = time.perf_counter()
        out = {"final": final,
               "agg_dev": np.array([[s_dev["agg"][nm][c] for c in range(3)] for nm in s_dev["names"]]),
               "names": np.array(s_dev["names"])}
        rep["write_s"] = round(time.perf_counter() - t0, 4)
        return out, rep
