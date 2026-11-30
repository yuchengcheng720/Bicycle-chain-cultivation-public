"""Relay-BP whole-graph batch decode (route2production_gpu single route;
the production subset of the authors' GPU development code).

RelayGpu = the pure-numpy table source RelayTables (relay/tables/edge_tables.py, byte-identical to the
RelayBpMegaTriton tables of the patched tridec backend; see tests/test_decode_tables.py) + the native batch
lockstep scheduler RelayNative (relay/relay_native.py). The production seven params + dtype come from
the config constant D.RELAY_PROD_KW; the gamma seed D.RELAY_GAMMA_SEED; the table block width D.RELAY_TABLE_BLOCK.

Not included in this package: a Triton megakernel decode path and a fallback to it (an unavailable native
module is an error), check-record reading and parameter injection from records (fma_mode/wtree are config
constants), CPU reference/self-checks/smoke/CLI, and sys.path injection.
"""
from __future__ import annotations

import time

from route2production_gpu.config import defaults as D
from route2production_gpu.relay.relay_native import RelayNative
from route2production_gpu.relay.tables.edge_tables import RelayTables

__all__ = ["RelayGpu"]


class RelayGpu:
    """Relay-BP batch decode module (construct once, decode_batch reuses across batches).

    decode_batch returns a dict (eh (N,S) uint8 or None / predicted (S,K) uint8 /
    iters_mean / iters_max / legs_mean / ms_per_shot); the per-shot statistics live in
    ``self.last_stats`` (nconv / legs / iters / best_w, per-shot arrays; plus cap_hit / n_cap_hit: the batch's cap-frozen shot count,
    summed per wave)."""

    def __init__(self, H, priors, A=None, device="cuda"):
        kw = dict(D.RELAY_PROD_KW)
        self.prod_kw = dict(kw)
        self.A = A
        self.n_obs = None if A is None else int(A.shape[0])
        self.device = str(device)
        t0 = time.perf_counter()
        self.tables = RelayTables(H, priors, gamma_seed=D.RELAY_GAMMA_SEED,
                                  block=D.RELAY_TABLE_BLOCK, **kw)
        self.native = RelayNative(self.tables, A=A, device=self.device)
        self.build_s = time.perf_counter() - t0
        self.n_bits = int(self.tables.n_bits)
        self.n_checks = int(self.tables.n_checks)
        self.n_edges = int(self.tables.n_edges)
        self.last_stats = None

    def decode_batch(self, dets, reps=1, return_eh=True):
        """dets (S,C) bool (ndarray or torch) -> see the class docstring. With return_eh=False
        eh=None (saves the device-side transpose and D2H; the production pipeline decode uses this convention)."""
        r = self.native.decode_batch(dets, reps, return_eh=return_eh)
        st = self.native.last_stats
        self.last_stats = dict(nconv=st["nconv"], legs=st["legs"],
                               iters=st["iters"], best_w=st["best_w"],
                               cap_hit=bool(st["cap_hit"]),
                               n_cap_hit=int(st["n_cap_hit"]))   # cap-hit passthrough
        return r
