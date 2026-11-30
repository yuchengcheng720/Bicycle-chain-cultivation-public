# -*- coding: utf-8 -*-
"""Relay-BP hard decision + two-sector forced-gap soft output (the module's public interface).

  dec = SoftOutputDecoder(sw, seed=S)    # sw = build_route1(..., version="stim") (switching/routes/route1.py); default relay
                                         # backend "fast" (relay_bp_bc, seed = the run-level seed) with the
                                         # generic RELAY_KWARGS (alpha 0.85)
  dec = SoftOutputDecoder(sw, seed=S, relay_kwargs=production_relay_kwargs("BC(3,7)"))   # module baseline
                                         # with the BC(3,7) alpha 1.15 override; the formal runs pass their own
                                         # seven parameters (paper Table V, see README)
  out = dec.decode(dets)                 # dets: (n, num_detectors) bool/uint8
  out["predicted"]   (n, k) uint8    Relay-BP observable-flip prediction on the full DEM (all detectors);
                                     k = number of observables (4l in the stim_ref / route-1 circuits, 12 at l=3)
  out["converged"]   (n,) bool       Relay converged
  out["iterations"]  (n,) int32      Relay iteration count (relay_bp 0.1.0 convention)
  out["gap"]         (n,) float64    forced gap (nan = some sub-problem failed verified_decode)
  out["g_eff"]       (n,) float64    primary confidence: converged and all sub-problems passed ? gap
                                     : -inf (non-converged / failed shots take the lowest quantile)
  out["q_balanced"]  (n,) float64    the reference's empirical ranking quantity (comparison only;
                                     -inf where g_eff is -inf)
  out["decode_ok"]   (n,) bool       all BP-OSD sub-problems passed verified_decode
  out["gap_aug"]     (n,) float64    augmented gap (see below, unpenalised)
  out["g_eff_aug"]   (n,) float64    **the production selection quantity**: (converged and all
                                     sub-problems passed ? gap_aug : -inf)
                                     - c*log1p(iterations)^0.9, c = aug_iter_penalty_c (default
                                     AUG_ITER_PENALTY_C = 2.4; -inf stays -inf). c=0 gives the
                                     unpenalised value bit for bit.

Confidence convention (order-preserving): shots that did not converge or whose
sub-problems did not all pass take -inf - they are not flattened to 0. The flattening convention had
two defects: 0 ranks above every genuinely negative gap, burying the deterministic-failure population
(non-converged shots with a 100% failure rate) in the middle of the ranking, and the tau=0 acceptance
rule conf >= tau would wrongly accept them. -inf occupies the lowest quantile both in the sweep
(acceptance_curve.sweep maps non-finite values to -inf) and under any ordering / quantile consumer.

Augmented gap (this module's addition; the reference's gap / g_eff fields are kept unchanged alongside):
the true value of forced_i is "the most likely solution within the class where bit i is flipped",
while BP-OSD only returns a feasible solution (a lower bound). Two additional feasible candidates are
taken into the max:
  (a) the all-pinned problem: all 2l bits of the sector pinned, only bit i flipped (same matrix and the same BP-OSD
      decoder as the same problem);
  (b) the same solution plus one dangling column flipping only observable i (in this circuit = the
      p_init mechanism) ==> gap_aug <= -log(p_init/(1-p_init)).
The max can only move forced closer to the true optimum, so gap_aug <= gap always holds (asserted).

Two-sector gap: each sector s gets 1 same problem (all 2l of that sector's Relay logical bits pinned)
plus 2l forced problems (one bit flipped each). forced_i changes only sector i's solution while the
other sector keeps its same solution, so
  gap = S_same_total - max_i S_forced_total_i = min_s ( same_s - max_{i in s} forced_{s,i} )
(the generalisation of the reference gap_two_sector's "the other sector's contribution cancels
exactly" to the case where both sectors carry observables).
Cost: 1 Relay call + up to 2(1 + 4l) BP-OSD problems per unique syndrome (2(1 + 2l) in the reference
convention + 4l for the augmented candidates; 26 = 14 + 12 at l=3, 42 at l=5; paper Appendix F 2);
identical syndromes within a batch are solved once, and sector sub-problems
are cached by (sector syndrome, sector logical bits) (BP-OSD is deterministic, the cache is exact).

Performance implementation (output bitwise unchanged, equivalence pinned by tests): the sub-problem
matrices [H;A] / [H;A_i] depend only on the sector and the bit index, so they are pre-built once at
construction (shared by the BP-OSD decoders and the verification); each problem then only assembles
its syndrome vector. The sector cache is an LRU of CACHE_LIMIT entries per sector (evicting the least
recently used one by one) with compact entries (key = sector syndrome + logical bits packbits,
value = one float64 byte block), persisting across chunks within one worker. The cache only decides
*which* sub-problems are re-solved by BP-OSD and never changes a result - the precondition being that
the BP-OSD decoder objects carry no cross-call state (checked in tests).

====================================================================================================
Relay backend (fast; the only backend of this release)
====================================================================================================
fast (default): _vendor/relay_fast.FastRelayDecoder (relay_bp_bc 0.2.2+bc.fast1). The constructor
parameter seed is the run-level seed; each syndrome row first resets the decoder, then is seeded with
the row seed blake2b-64(domain label || seed || detector count || syndrome packbits) (gate A pins:
equivalent to constructing a fresh relay_bp 0.1.0 RelayDecoder(seed=row seed) per row and decoding it
alone). iterations uses the relay_bp 0.1.0 convention (= the 0.2.2-reported value minus
the number of converged legs), which is what the q_balanced / g_eff_aug iteration penalties consume.
Every per-row field of decode (ROW_FIELDS) is therefore determined by (seed, syndrome) alone: the
decode entry point keeps a whole-row LRU cache keyed by the syndrome bytes (row_cache_size entries,
persisting across calls and chunks; the value is one fixed-length record, no posteriors), and misses
go to decode_unique (the sector BP-OSD cache stays as is). Hits and misses go through the same record
path, so the cache switch, capacity and hits never change the output (pinned by
tests/test_soft_output_fast.py). The fast decoder's internal LRU is off (cache_size=0; covered by the
whole-row cache). The fast backend must not be re-bound via `dec.relay = RelayDecoder(...)`
(decode raises TypeError).
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import stim

from _vendor.forced_gap import (BPOSD_KWARGS, forced_syndrome, same_syndrome, stack_forced_matrix,
                                stack_same_matrix, verified_decode)
from _vendor.relay_core import dem_to_relay_inputs
from sector_matrices import observable_basis, sector_matrices, sector_matrices_from_dem

#: Sector sub-problem cache capacity (entries per sector, LRU with item-by-item eviction). Compact
#: entries measure about 0.35 KB; full occupancy 2x200k x 0.36 KB is roughly 0.14 GB per worker.
#: Only hit rate and memory are affected, never any output.
CACHE_LIMIT = 200_000
BACKENDS = ("relay",)
#: Relay backend of the relay mode: fast = relay_bp_bc 0.2.2+bc.fast1 (_vendor/relay_fast.py: per-row
#: reset, the row seed determined only by the run seed and the syndrome). It is the only backend.
RELAY_BACKENDS = ("fast",)
DEFAULT_RELAY_BACKEND = "fast"
#: Whole-row result cache capacity for the fast backend (entries, LRU with item-by-item eviction).
#: One entry = key (syndrome packbits, 19 B at 150 detectors) + value (one ROW_FIELDS fixed-length
#: record, 66 B at k=12) + OrderedDict overhead, about 0.25 KB per entry, ~50 MB per worker at 200k
#: entries. Only hit rate and memory are affected, never the output.
ROW_CACHE_LIMIT = 200_000
#: All per-row fields returned by decode_unique (relay mode) - the whole-row cache stores and reads
#: them by this list; if decode_unique adds or removes a field, the assertion at _row_dtype fires.
ROW_FIELDS = ("predicted", "converged", "iterations", "gap", "g_eff", "q_balanced", "decode_ok", "gap_aug", "g_eff_aug")

# Iteration penalty of the production selection quantity g_eff_aug:
# g_eff_aug = g_eff_aug_unpen - C*log1p(iterations)^EXP. Same formula and constants as the
# Q_balanced of _vendor/forced_gap.soft_scores (the reference's empirical ranking quantity).
AUG_ITER_PENALTY_C = 2.4
AUG_ITER_PENALTY_EXP = 0.9


def iter_penalty(iterations, c: float = AUG_ITER_PENALTY_C) -> np.ndarray:
    """c*log1p(iterations)^AUG_ITER_PENALTY_EXP (float64); the single computation point shared by
    q_balanced and g_eff_aug."""
    return c * np.log1p(np.asarray(iterations).astype(np.float64)) ** AUG_ITER_PENALTY_EXP


def combine_sector_gaps(same: list[float], forced: list[np.ndarray]) -> float:
    """Two-sector gap: computed by the full definition S_same_total - max_i S_forced_total_i, and
    asserted equal to min_s(same_s - max forced_s)."""
    total_same = float(sum(same))
    forced_total = [f + (total_same - s) for s, f in zip(same, forced)]
    gap = total_same - max(float(np.max(f)) for f in forced_total)
    alt = min(s - float(np.max(f)) for s, f in zip(same, forced))
    assert abs(gap - alt) < 1e-7 * max(1.0, abs(gap)), "two-sector gap cancellation identity violated"
    return gap


class SoftOutputDecoder:
    def __init__(self, switch, *, seed: int = 0, backend: str | None = None,
                 aug_iter_penalty_c: float = AUG_ITER_PENALTY_C, relay_kwargs: dict | None = None,
                 relay_backend: str | None = None, row_cache_size: int = ROW_CACHE_LIMIT,
                 dem: stim.DetectorErrorModel | None = None, sector_det_mask: np.ndarray | None = None):
        """relay_backend (None = the default "fast"): the Relay backend of this release, the
                relay_bp_bc fast build. seed is the **run-level seed** (0 <= seed < 2^64; default 0):
                each syndrome row first resets the decoder, then is seeded with the row seed
                blake2b-64(domain label || seed || detector count || syndrome), so a syndrome's whole
                row of output depends only on (seed, syndrome) - never on batch composition or call
                history; the decode entry point additionally keeps a whole-row LRU cache
                (row_cache_size entries; 0 = off, in-batch dedup still applies). Re-binding
                `dec.relay = RelayDecoder(...)` is not allowed (decode raises TypeError); to change
                the seed, construct a new decoder.
        relay_kwargs=None uses the generic RELAY_KWARGS for the fast backend.

        External DEM (used by route 2; with both defaulting to None the original path is taken and
        the output is bitwise unchanged):
          dem: Relay and the sector sub-problems use this stim.DetectorErrorModel instead of
               regenerating one from the circuit (detector and observable counts must match
               switch.circuit) - route 2 passes the L'-corrected DEM (the dem_lprime entry of the
               switching module's twin-gate check).
          sector_det_mask: bool[num_detectors]. When given, the sector sub-problems are built on the
               "sub-DEM": only columns whose detectors all fall inside the mask are kept, and the
               sector rows = mask AND that sector (sector_matrices_from_dem); route 2 passes
               layer > 3 (layers <= 3 are hard-postselected, accepted shots are all zero on those
               detectors).
          When either is given, the sector matrices always come from the DEM-level projection
          (sector_matrices_from_dem), never from filter_circuit."""
        from ldpc.bposd_decoder import BpOsdDecoder

        circuit: stim.Circuit = switch.circuit
        if not isinstance(circuit, stim.Circuit):
            raise TypeError("the switch circuit must be a stim circuit (version='stim')")
        self.num_detectors = int(circuit.num_detectors)
        self.num_observables = int(circuit.num_observables)
        self.backend = backend if backend is not None else "relay"
        # g_eff_aug iteration penalty coefficient: the default 2.4 is the production convention;
        # 0 gives the unpenalised value (used to keep one run's convention consistent on --resume)
        self.aug_iter_penalty_c = float(aug_iter_penalty_c)
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, valid: {BACKENDS} (None means relay)")
        relay_backend = DEFAULT_RELAY_BACKEND if relay_backend is None else relay_backend
        if relay_backend not in RELAY_BACKENDS:
            raise ValueError(f"unknown relay_backend {relay_backend!r}, valid: {RELAY_BACKENDS}")
        self.relay_backend = relay_backend
        # No DEM text round-trip (stim.DetectorErrorModel(str(...))): the stim object is used
        # directly and the priors never pass through printing/parsing; the round-trip is lossless on
        # Linux (bitwise identical before and after) and on Windows it removes a source of ulp
        # differences from stim's printing precision (see the cross-platform notes).
        external = dem is not None or sector_det_mask is not None
        if dem is None:
            self.dem = circuit.detector_error_model(decompose_errors=False)
        else:
            if not isinstance(dem, stim.DetectorErrorModel):
                raise TypeError("dem must be a stim.DetectorErrorModel")
            if dem.num_detectors != self.num_detectors or dem.num_observables != self.num_observables:
                raise ValueError(f"external DEM dimensions ({dem.num_detectors}, {dem.num_observables}) != "
                                 f"circuit ({self.num_detectors}, {self.num_observables})")
            self.dem = dem
        self.relay_inputs = dem_to_relay_inputs(self.dem)
        # relay_kwargs=None = the generic RELAY_KWARGS (alpha 0.85; the corpus gates depend on this
        # default - do not change it). The formal runs pass relay_kwargs explicitly: route 1 (BC(3,7))
        # switching/routes/route1.py RELAY_KWARGS_ROUTE1, route 2 (BC(5,13))
        # route2production_gpu/config/decode.py RELAY_PROD_KW; both are the paper's Table V.
        from _vendor.relay_core import RELAY_KWARGS
        from _vendor.relay_fast import FastRelayDecoder
        # The fast decoder's internal cross-call LRU is off (cache_size=0): the whole-row cache above
        # it already covers it, and in-batch dedup still applies
        self.relay = FastRelayDecoder(self.relay_inputs, run_seed=seed,
                                      relay_kwargs=dict(RELAY_KWARGS) if relay_kwargs is None else relay_kwargs,
                                      cache_size=0)
        self.relay_seed = int(seed)
        # Whole-row cache (only meaningful for the fast backend: its row output depends on the
        # syndrome alone, so it can be cached per syndrome)
        if int(row_cache_size) < 0:
            raise ValueError("row_cache_size >= 0")
        self.row_cache_size = int(row_cache_size)
        self._row_cache: OrderedDict = OrderedDict()
        self.row_cache_stats = {"hits": 0, "misses": 0, "evictions": 0}
        self._row_dtype = np.dtype([("predicted", np.uint8, (self.num_observables,)), ("converged", np.bool_),
                                    ("iterations", np.int32), ("gap", np.float64), ("g_eff", np.float64),
                                    ("q_balanced", np.float64), ("decode_ok", np.bool_), ("gap_aug", np.float64),
                                    ("g_eff_aug", np.float64)])
        assert self._row_dtype.names == ROW_FIELDS
        obs_basis = observable_basis(switch.observables)
        if external:
            self.sectors = [sector_matrices_from_dem(self.dem, switch.detector_basis, obs_basis, s,
                                                     det_mask=sector_det_mask) for s in (0, 1)]
        else:
            self.sectors = [sector_matrices(circuit, switch.detector_basis, obs_basis, s) for s in (0, 1)]
        self._bposd = []
        for sec in self.sectors:
            H, A = sec["H"], sec["A"]
            k = A.shape[0]
            chan = sec["priors"].tolist()
            # The sub-problem matrices depend only on the sector and the bit index: pre-built once,
            # shared by decoder construction and per-problem verification (= build_*_problem(...)[0],
            # bitwise identical)
            sec["M_same"] = stack_same_matrix(H, A)
            sec["M_forced"] = [stack_forced_matrix(H, A, i) for i in range(k)]
            same = BpOsdDecoder(sec["M_same"], error_channel=chan, **dict(BPOSD_KWARGS))
            forced = [BpOsdDecoder(sec["M_forced"][i], error_channel=chan, **dict(BPOSD_KWARGS)) for i in range(k)]
            self._bposd.append((same, forced))
            sec["logp"] = np.log(sec["priors"] / (1.0 - sec["priors"]))
            # the most likely "flips only it, no detector" column per observable (-inf when absent)
            dl = np.full(k, -np.inf)
            Hc, Ac = H.tocsc(), A.tocsc()
            for c in np.flatnonzero((np.diff(Hc.indptr) == 0) & (np.diff(Ac.indptr) == 1)):
                o = int(Ac.indices[Ac.indptr[c]])
                dl[o] = max(dl[o], sec["logp"][c])
            sec["dangling_logp"] = dl
        # Sector sub-problem cache (LRU, see "Performance implementation" in the module docstring);
        # cache_limit may be changed per instance (tests use tiny values to check the cache does not
        # change the output)
        self._cache: list[OrderedDict] = [OrderedDict(), OrderedDict()]
        self.cache_limit = CACHE_LIMIT
        self.cache_stats = {"hits": 0, "misses": 0}

    @staticmethod
    def _cache_key(syn: np.ndarray, bits: np.ndarray) -> bytes:
        """Sector cache key: 0/1 inputs packed with packbits (fixed width within a sector, injective);
        non-0/1 inputs fall back to raw bytes plus a marker (different length, no collision with the
        packed keys)."""
        v = np.concatenate((syn, bits))
        if v.size and v.max() > 1:
            return b"\xff" + syn.tobytes() + b"|" + bits.tobytes()
        return np.packbits(v).tobytes()

    @staticmethod
    def _pack_scores(same: float, forced: np.ndarray, ok: bool, aug: np.ndarray) -> bytes:
        return np.concatenate(([same, 1.0 if ok else 0.0], forced, aug)).astype(np.float64, copy=False).tobytes()

    @staticmethod
    def _unpack_scores(blob: bytes):
        a = np.frombuffer(blob, dtype=np.float64)
        k = (a.size - 2) // 2
        return float(a[0]), a[2:2 + k].copy(), bool(a[1] != 0.0), a[2 + k:].copy()

    # ---- single-sector sub-problems: returns (same_score, forced_scores[k], ok, forced_aug[k]) ----
    def _sector_scores(self, s: int, syn: np.ndarray, bits: np.ndarray):
        cache = self._cache[s]
        key = self._cache_key(syn, bits)
        blob = cache.get(key)
        if blob is not None:
            cache.move_to_end(key)
            self.cache_stats["hits"] += 1
            return self._unpack_scores(blob)
        self.cache_stats["misses"] += 1
        sec = self.sectors[s]
        A, logp = sec["A"], sec["logp"]
        M_same, M_forced = sec["M_same"], sec["M_forced"]
        same_dec, forced_dec = self._bposd[s]
        ok = True
        e = verified_decode(same_dec, M_same, same_syndrome(syn, bits))
        same = np.nan if e is None else float(e @ logp)
        ok &= e is not None
        forced = np.full(A.shape[0], np.nan)
        for i in range(A.shape[0]):
            e = verified_decode(forced_dec[i], M_forced[i], forced_syndrome(syn, bits, i))
            if e is None:
                ok = False
            else:
                forced[i] = float(e @ logp)
        # augmented candidates: (a) all pinned, bit i flipped; (b) same solution + the dangling
        # column flipping only observable i
        aug = forced.copy()
        for i in range(A.shape[0]):
            flipped = bits.copy()
            flipped[i] ^= 1
            e = verified_decode(same_dec, M_same, same_syndrome(syn, flipped))
            if e is not None:
                aug[i] = np.fmax(aug[i], float(e @ logp))
            if np.isfinite(same) and np.isfinite(sec["dangling_logp"][i]):
                aug[i] = np.fmax(aug[i], same + sec["dangling_logp"][i])
        cache[key] = self._pack_scores(same, forced, ok, aug)
        if len(cache) > self.cache_limit:
            cache.popitem(last=False)
        return same, forced, ok, aug

    def decode_unique(self, dets: np.ndarray) -> dict:
        """Row-by-row decoding (no dedup)."""
        dets = np.ascontiguousarray(dets, dtype=np.uint8)
        n = dets.shape[0]
        r = self.relay.decode_batch(dets)
        gap = np.full(n, np.nan)
        gap_aug = np.full(n, np.nan)
        ok = np.zeros(n, bool)
        for j in range(n):
            same, forced, aug, good = [], [], [], True
            for s, sec in enumerate(self.sectors):
                sm, fs, o, fa = self._sector_scores(s, dets[j, sec["det_idx"]], r["predicted"][j, sec["obs_idx"]])
                same.append(sm)
                forced.append(fs)
                aug.append(fa)
                good &= o
            ok[j] = good
            if good:
                gap[j] = combine_sector_gaps(same, forced)
                gap_aug[j] = combine_sector_gaps(same, aug)
                assert gap_aug[j] <= gap[j] + 1e-9, "augmented candidates can only lower the gap"
        eff = r["converged"] & ok
        g_eff = np.where(eff, gap, -np.inf)
        q_bal = g_eff - iter_penalty(r["iterations"])          # reference-form comparison quantity, always 2.4
        g_eff_aug = np.where(eff, gap_aug, -np.inf)
        if self.aug_iter_penalty_c != 0.0:                     # c=0: no subtraction, unpenalised value bitwise
            g_eff_aug = g_eff_aug - iter_penalty(r["iterations"], self.aug_iter_penalty_c)
        return {"predicted": r["predicted"], "converged": r["converged"], "iterations": r["iterations"],
                "gap": gap, "g_eff": g_eff, "q_balanced": q_bal, "decode_ok": ok,
                "gap_aug": gap_aug, "g_eff_aug": g_eff_aug}

    def _decode_rows_cached(self, uniq: np.ndarray) -> np.ndarray:
        """Unique syndromes (packed rows) -> an array of fixed-length ROW_FIELDS records. The whole-row
        LRU is consulted first; misses go to decode_unique in one call and the results are written
        back. Hits and misses go through the same record path (missed rows are also output via the
        record array), so the cache switch, capacity and hits never change the output bytes."""
        n = uniq.shape[0]
        rec = np.empty(n, dtype=self._row_dtype)
        keys = [uniq[j].tobytes() for j in range(n)]
        cache, st = self._row_cache, self.row_cache_stats
        hit_idx, hit_blobs, miss_idx = [], [], []
        for j, key in enumerate(keys):
            blob = cache.get(key) if self.row_cache_size > 0 else None
            if blob is None:
                miss_idx.append(j)
            else:
                cache.move_to_end(key)
                hit_idx.append(j)
                hit_blobs.append(blob)
        st["hits"] += len(hit_idx)
        st["misses"] += len(miss_idx)
        if hit_idx:
            rec[np.asarray(hit_idx)] = np.frombuffer(b"".join(hit_blobs), dtype=self._row_dtype)
        if miss_idx:
            mi = np.asarray(miss_idx)
            res = self.decode_unique(np.unpackbits(uniq[mi], axis=1, count=self.num_detectors))
            if set(res) != set(ROW_FIELDS):
                raise AssertionError(f"decode_unique fields {sorted(res)} != whole-row cache fields {sorted(ROW_FIELDS)}")
            sub = np.empty(len(mi), dtype=self._row_dtype)
            for f in ROW_FIELDS:
                sub[f] = res[f]
            rec[mi] = sub
            if self.row_cache_size > 0:
                for t, j in enumerate(miss_idx):
                    cache[keys[j]] = sub[t].tobytes()
                    if len(cache) > self.row_cache_size:
                        cache.popitem(last=False)
                        st["evictions"] += 1
        return rec

    def cache_info(self) -> dict:
        """Cache statistics (cumulative): the whole-row cache and the sector BP-OSD sub-problem cache."""
        info = {"relay_backend": self.relay_backend,
                "sector": {**getattr(self, "cache_stats", {}), "limit": getattr(self, "cache_limit", None)}}
        if getattr(self, "relay_backend", None) == "fast":
            info["row"] = {**self.row_cache_stats, "entries": len(self._row_cache), "limit": self.row_cache_size}
        return info

    def decode(self, dets: np.ndarray) -> dict:
        """Identical syndromes within a batch are solved once and the results are expanded per row
        (additionally through the whole-row LRU cache)."""
        dets = np.asarray(dets)
        if dets.ndim != 2 or dets.shape[1] != self.num_detectors:
            raise ValueError("dets must have shape (n, num_detectors)")
        packed = np.packbits(dets.astype(bool), axis=1)
        uniq, inverse = np.unique(packed, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        from _vendor.relay_fast import FastRelayDecoder
        if not isinstance(self.relay, FastRelayDecoder):
            raise TypeError("the fast backend's Relay was re-bound to a non-FastRelayDecoder (the "
                            "whole-row cache would be invalidated); construct a new decoder instead")
        rec = self._decode_rows_cached(uniq)
        out = {f: np.ascontiguousarray(rec[f])[inverse] for f in ROW_FIELDS}
        out["num_unique"] = int(len(uniq))
        return out
