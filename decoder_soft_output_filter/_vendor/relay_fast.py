# -*- coding: utf-8 -*-
"""Wrapper around the vendored ``relay_bp_bc`` fast Relay decoder (per-row seeding).

The backend is the vendored `relay_bp_bc 0.2.2+bc.fast1` build: the PyPI package `relay-bp` 0.2.2
renamed to an independent package, plus a per-row-seeded entry point and output-preserving speedups
(patch series, hashes and build recipes: ``vendor/relay_bp_bc/`` at the repository root, see its
README.md and PROVENANCE.md). This is the default Relay backend of ``SoftOutputDecoder``
(relay_backend="fast", internal cross-call cache off - cache_size=0 - because the whole-row cache of
SoftOutputDecoder supersedes it).

Semantics (the only difference from ``relay_core.RelayDecoder.decode_batch`` on relay_bp 0.1.0 is the
seeding):
- each syndrome row first calls ``initialize_decoder()``, then re-seeds the Relay-leg RNG from a
  **row seed** via ``StdRng::seed_from_u64(seed)``, then decodes. The row seed is
  blake2b(domain label || run-level seed || detector count || packed syndrome bytes) and depends on
  nothing but the run-level seed and that syndrome (domain label and detector count are constants) -
  no chunk number, in-batch position or worker, and no Python ``hash()``. A row's output therefore
  does not depend on batch composition, chunking or worker, and can be cached across batches.
- gate A (``tests/test_relay_bc_gates.py``) pins: under the same row seed, decoding is bitwise equal
  to constructing a fresh 0.1.0 decoder with ``seed=row seed`` and decoding that single row
  (predicted and f64 posteriors bitwise equal; iteration counts equal in the 0.1.0 convention).
- iteration counts: the 0.2.2-reported ``iterations_raw`` counts one extra iteration per converged
  leg compared to 0.1.0 (0.1.0 does not count the round in which it converges, 0.2.2 does); the
  externally visible ``iterations`` uses the 0.1.0 convention =
  iterations_raw - n_conv_legs, with n_conv_legs returned per row by the Rust extension (not a
  hard-coded "minus 5").

Caching: in-batch deduplication plus a cross-call LRU (key = packed syndrome bytes; the value stores
only the packed predicted bits, converged, and the two iteration counts - no posteriors).
"""
from __future__ import annotations

import hashlib
import platform
import sys
import time
from collections import OrderedDict

import numpy as np

RELAY_PARAM_KEYS = ("alpha", "gamma0", "gamma_dist_interval", "num_sets", "pre_iter", "set_max_iter", "stop_nconv")
SEED_DOMAIN = b"bc_cultivation/relay_bp_bc/row_seed/v1"
EXPECTED_VERSION = "0.2.2+bc.fast1"
DEFAULT_CACHE_SIZE = 100_000          # entries; about 0.2 KB (Python objects) per entry, ~20 MB at 100k

#: vendored builds (repository-root ``vendor/relay_bp_bc/wheels/``): (platform.system(), CPython tag)
#: -> wheel file name and sha256, plus the extension-module path inside the wheel and its sha256.
#: The Linux wheel is built by ``vendor/relay_bp_bc/build_wheel.sh`` (manylinux_2_28), the Windows
#: wheel by ``vendor/relay_bp_bc/build_wheel_win.sh`` (x86_64-pc-windows-gnullvm + llvm-mingw UCRT);
#: both use the same patch series and release profile. Sources and hashes: vendor/relay_bp_bc/PROVENANCE.md.
#: Used by: the run_formal manifest (records "the wheel of this platform"), test_installed_builds and
#: tests/platform_acceptance.py (verify the installed extension).
VENDORED_BUILDS = {
    ("Linux", "cp313"): {
        "wheel": "relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl",
        "wheel_sha256": "0fd97fbe738d3b3b89c28cbb2b39cb2793b516a99b6aa241008edb11855d54f4",
        "ext": "relay_bp_bc/_relay_bp_bc.cpython-313-x86_64-linux-gnu.so",
        "ext_sha256": "51a7644dd4e0721e1a2ad660b285981479ad924045125ca107dfafe3eae5ccea"},
    ("Windows", "cp313"): {
        "wheel": "relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl",
        "wheel_sha256": "090502aa04bda6e4ec23c15d3118ee5fcc4a7c0fc49a6ad7ac19f157ba79603d",
        "ext": "relay_bp_bc/_relay_bp_bc.cp313-win_amd64.pyd",
        "ext_sha256": "63e7e4d9bdfe2f7ac8fadfdf58d601c3112b542fb5eb671bebd1dee11057e581"},
}
EXT_GLOBS = ("_relay_bp_bc*.so", "_relay_bp_bc*.pyd")


def python_tag() -> str:
    """CPython tag of the current interpreter, e.g. cp313."""
    return f"cp{sys.version_info[0]}{sys.version_info[1]}"


def vendored_build(system: str | None = None, tag: str | None = None) -> dict | None:
    """Vendored-build entry for this platform (or the given one); None when no build matches."""
    key = (platform.system() if system is None else system, python_tag() if tag is None else tag)
    b = VENDORED_BUILDS.get(key)
    return None if b is None else {"system": key[0], "tag": key[1], **b}


def installed_extension() -> tuple[str | None, str | None, str | None]:
    """(relay-bp-bc version, installed extension-module path, its sha256); (None, None, None) when not
    installed. Locates the package directory via find_spec without importing the extension; on Linux
    looks for ``_relay_bp_bc*.so``, on Windows for ``_relay_bp_bc*.pyd``."""
    import importlib.util
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path
    try:
        ver = version("relay-bp-bc")
    except PackageNotFoundError:
        return None, None, None
    spec = importlib.util.find_spec("relay_bp_bc")
    if not (spec and spec.origin):
        return ver, None, None
    d = Path(spec.origin).parent
    exts = sorted(p for g in EXT_GLOBS for p in d.glob(g))
    if not exts:
        return ver, None, None
    return ver, str(exts[0]), hashlib.sha256(exts[0].read_bytes()).hexdigest()


def syndrome_key(row: np.ndarray) -> bytes:
    """One 0/1 syndrome row -> packed bytes (np.packbits, bitorder little)."""
    return np.packbits(np.asarray(row, dtype=np.uint8), bitorder="little").tobytes()


def row_seed(run_seed: int, key: bytes, num_detectors: int) -> int:
    """Row seed (u64) = the little-endian integer of blake2b-64(SEED_DOMAIN || run_seed u64 LE ||
    num_detectors u32 LE || packed syndrome bytes)."""
    run_seed = int(run_seed)
    if not 0 <= run_seed < 2 ** 64:
        raise ValueError("run_seed must be in [0, 2^64)")
    h = hashlib.blake2b(digest_size=8)
    h.update(SEED_DOMAIN)
    h.update(run_seed.to_bytes(8, "little"))
    h.update(int(num_detectors).to_bytes(4, "little"))
    h.update(key)
    return int.from_bytes(h.digest(), "little")


def _check_relay_kwargs(relay_kwargs: dict) -> dict:
    """Same interface as production_relay_kwargs: exactly the 7 keys, no more and no fewer
    (guards against silently ignoring mistyped keys)."""
    keys = set(relay_kwargs)
    if keys != set(RELAY_PARAM_KEYS):
        raise ValueError(f"relay_kwargs must have exactly the keys {RELAY_PARAM_KEYS}; got {sorted(keys)}")
    kw = dict(relay_kwargs)
    kw["gamma_dist_interval"] = tuple(float(x) for x in kw["gamma_dist_interval"])
    for k in ("num_sets", "pre_iter", "set_max_iter", "stop_nconv"):
        kw[k] = int(kw[k])
    kw["alpha"] = float(kw["alpha"])
    kw["gamma0"] = float(kw["gamma0"])
    return kw


class FastRelayDecoder:
    """Per-row-seeded Relay (the relay_bp_bc fast build) + in-batch dedup + cross-call LRU cache.

    inputs: a ``relay_core.RelayDemInputs`` (from dem_to_relay_inputs) or an (H, priors, A) triple
    (scipy sparse or dense both work). run_seed: the run-level seed (0 <= . < 2^64).
    relay_kwargs: the seven parameters (same interface as production_relay_kwargs).
    cache_size: LRU entry limit; 0 = no cross-call caching (in-batch dedup still applies).
    precision: "f32" (default, production) or "f64".
    """

    def __init__(self, inputs, *, run_seed: int, relay_kwargs: dict, cache_size: int = DEFAULT_CACHE_SIZE,
                 precision: str = "f32", check_version: bool = True):
        import relay_bp_bc
        if check_version:
            from importlib.metadata import version
            got = version("relay-bp-bc")
            if got != EXPECTED_VERSION:
                raise RuntimeError(f"relay-bp-bc is {got}, expected {EXPECTED_VERSION}")
        if hasattr(inputs, "check_matrix"):
            H, priors, A = inputs.check_matrix, inputs.error_priors, inputs.observables_matrix
        else:
            H, priors, A = inputs
        self.run_seed = int(run_seed)
        row_seed(self.run_seed, b"", 0)                         # range check
        self.relay_kwargs = _check_relay_kwargs(relay_kwargs)
        cls = {"f32": relay_bp_bc.SeededRelayDecoderF32, "f64": relay_bp_bc.SeededRelayDecoderF64}[precision]
        self.precision = precision
        self._dec = cls(H, np.ascontiguousarray(priors, dtype=np.float64), A, **self.relay_kwargs)
        self.num_detectors = int(self._dec.num_detectors)
        self.num_observables = int(self._dec.num_observables)
        self.num_columns = int(self._dec.num_columns)
        self.cache_size = int(cache_size)
        if self.cache_size < 0:
            raise ValueError("cache_size >= 0")
        self._cache: OrderedDict[bytes, tuple] = OrderedDict()
        self.stats = {"calls": 0, "rows": 0, "batch_duplicates": 0, "cache_hits": 0, "decoded": 0,
                      "evictions": 0, "decode_cpu_s": 0.0, "decode_wall_s": 0.0}

    # ---------------- basics: row-wise decode (no cache) ----------------
    def _check_detectors(self, detector_samples) -> np.ndarray:
        det = np.ascontiguousarray(detector_samples, dtype=np.uint8)
        if det.ndim != 2 or det.shape[1] != self.num_detectors:
            raise ValueError("detector_samples has the wrong shape")
        if det.size and det.max() > 1:
            raise ValueError("detector_samples must be 0/1")
        return det

    def seeds_for(self, detector_samples) -> np.ndarray:
        det = self._check_detectors(detector_samples)
        return np.fromiter((row_seed(self.run_seed, syndrome_key(r), self.num_detectors) for r in det),
                           dtype=np.uint64, count=det.shape[0])

    def decode_uncached(self, detector_samples, *, return_posteriors: bool = False, return_decoding: bool = False):
        """Decode row by row without touching the cache. Returns a dict: predicted (n,k) u8,
        converged bool, iterations (0.1.0 convention) int32, iterations_raw (0.2.2-reported) int32,
        n_conv_legs int32, num_executed_sets int32, decoding_quality f64 (sum of
        log((1-p)/p) over the best-leg solution), seeds u64, plus posterior_ratios
        (n,cols) f64 / decoding (n,cols) u8 on request."""
        det = self._check_detectors(detector_samples)
        seeds = self.seeds_for(det)
        n = det.shape[0]
        if n == 0:
            out = {"predicted": np.zeros((0, self.num_observables), np.uint8), "converged": np.zeros(0, bool),
                   "iterations": np.zeros(0, np.int32), "iterations_raw": np.zeros(0, np.int32),
                   "n_conv_legs": np.zeros(0, np.int32), "num_executed_sets": np.zeros(0, np.int32),
                   "decoding_quality": np.zeros(0, np.float64), "seeds": seeds}
            if return_posteriors:
                out["posterior_ratios"] = np.zeros((0, self.num_columns), np.float64)
            if return_decoding:
                out["decoding"] = np.zeros((0, self.num_columns), np.uint8)
            return out
        t0, c0 = time.perf_counter(), time.process_time()
        r = self._dec.decode_rows(det, seeds, return_posteriors=return_posteriors, return_decoding=return_decoding)
        self.stats["decode_wall_s"] += time.perf_counter() - t0
        self.stats["decode_cpu_s"] += time.process_time() - c0
        raw = np.asarray(r["iterations"], dtype=np.int64)
        nconv = np.asarray(r["num_conv_legs"], dtype=np.int64)
        old = raw - nconv
        if (old < 0).any():
            raise AssertionError("iterations_raw < n_conv_legs")
        out = {"predicted": np.ascontiguousarray(r["observables"], dtype=np.uint8),
               "converged": np.asarray(r["success"], dtype=bool),
               "iterations": old.astype(np.int32), "iterations_raw": raw.astype(np.int32),
               "n_conv_legs": nconv.astype(np.int32),
               "num_executed_sets": np.asarray(r["num_executed_sets"], dtype=np.int32),
               "decoding_quality": np.asarray(r["decoding_quality"], dtype=np.float64), "seeds": seeds}
        if return_posteriors:
            out["posterior_ratios"] = r["posterior_ratios"]
        if return_decoding:
            out["decoding"] = r["decoding"]
        return out

    # ---------------- main entry: dedup + cache ----------------
    def decode_batch(self, detector_samples) -> dict:
        """predicted (n,k) uint8, converged (n,) bool, iterations (0.1.0 convention) / iterations_raw /
        n_conv_legs (n,) int32. A syndrome's output is independent of batch composition, in-batch
        position and cache hits (gate C)."""
        det = self._check_detectors(detector_samples)
        n, k = det.shape[0], self.num_observables
        self.stats["calls"] += 1
        self.stats["rows"] += n
        packed = np.packbits(det, axis=1, bitorder="little")
        keys = [packed[i].tobytes() for i in range(n)]
        first: dict[bytes, int] = {}
        for i, key in enumerate(keys):
            first.setdefault(key, i)
        self.stats["batch_duplicates"] += n - len(first)
        local: dict[bytes, tuple] = {}
        todo_keys, todo_rows = [], []
        for key, i in first.items():
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                local[key] = hit
                self.stats["cache_hits"] += 1
            else:
                todo_keys.append(key)
                todo_rows.append(i)
        if todo_rows:
            r = self.decode_uncached(det[np.asarray(todo_rows)])
            self.stats["decoded"] += len(todo_rows)
            pred_packed = np.packbits(r["predicted"], axis=1, bitorder="little")
            for j, key in enumerate(todo_keys):
                val = (pred_packed[j].tobytes(), bool(r["converged"][j]), int(r["iterations"][j]),
                       int(r["iterations_raw"][j]))
                local[key] = val
                if self.cache_size > 0:
                    self._cache[key] = val
                    if len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                        self.stats["evictions"] += 1
        pred_packed = np.empty((n, (k + 7) // 8), np.uint8)
        conv = np.empty(n, bool)
        it_old = np.empty(n, np.int32)
        it_raw = np.empty(n, np.int32)
        for i, key in enumerate(keys):
            p, c, a, b = local[key]
            pred_packed[i] = np.frombuffer(p, np.uint8)
            conv[i], it_old[i], it_raw[i] = c, a, b
        pred = np.unpackbits(pred_packed, axis=1, count=k, bitorder="little").astype(np.uint8)
        return {"predicted": pred, "converged": conv, "iterations": it_old, "iterations_raw": it_raw,
                "n_conv_legs": (it_raw - it_old).astype(np.int32), "num_unique": len(first)}

    def cache_info(self) -> dict:
        s = dict(self.stats)
        s["cache_entries"] = len(self._cache)
        s["cache_size"] = self.cache_size
        uniq = s["cache_hits"] + s["decoded"]
        s["hit_rate_unique"] = s["cache_hits"] / uniq if uniq else 0.0
        s["decoded_fraction_rows"] = s["decoded"] / s["rows"] if s["rows"] else 0.0
        return s

    def clear_cache(self) -> None:
        self._cache.clear()
