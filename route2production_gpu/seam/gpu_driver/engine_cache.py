# -*- coding: utf-8 -*-
"""On-disk cache of engine build artifacts (brings schedule loading down to seconds).

Cold-start facts and motivation: ``load_schedule`` used to decompress members of the compressed npz
repeatedly inside the loop body (~160 s, 273k member reads; since fixed to one eager up-front load,
~3 s); on top of that, NVRTC engine construction added the bulk ``nvrtcCompileProgram`` ~41 s + table
packing ~5 s. This module stores **fully constructed artifacts** straight to disk; the next start just deserializes:

1. ``<key>.schedule.pkl``  — the Schedule object fully constructed by ``load_schedule``, pickled
   whole (the live objects ``_gpu_derive``/``_history_batch``/``_nvrtc_program`` are stripped and
   rebuilt lazily);
2. ``<key>.program.pkl``    — the constructed tables of ``NvrtcProgram`` (blob + all offsets/
   fixed-size metadata), skipping ``_build_tables`` (including its internal HistoryBatch);
3. ``<kern>.bin/.json``     — NVRTC precompiled artifacts (sm_XX CUBIN, PTX fallback), loaded on
   the next start via ``cuModuleLoadData`` with no compilation.

Cache key = ``CACHE_VERSION`` + engine revision (sha256 over the key gpu_driver sources) + the
schedule content fingerprint (byte sha256 of schedule.npz; kernel artifact keys are further hardened with the generated source sha256).
Key mismatch / corrupt file → automatic rebuild (a failed read counts as a miss; a failed write never blocks the build).
The cache is always on (config.driver.ENGINE_CACHE); ``MAGNA_BC_ENGINE_CACHE`` is in config.driver.RETIRED_ALGO_ENV, so setting it makes the process refuse to run.
The directory is set by the entry point via ``set_cache_root()`` (benches take ``config.driver.engine_cache_dir(runtime_env())``,
i.e. the whitelisted env ``R2P_ENGINE_CACHE_DIR`` or the in-package ``_build/engine_cache``); when unset it defaults to the latter.
Content-addressed entries + atomic replace-on-write make sharing one directory across instances safe.

GpuDerive (~1.4 s) and the torch-engine-side HistoryBatch (~0.25 s) are still rebuilt on the fly:
the program-evaluation path consumes their live objects directly, and the cost fits within the seconds-level budget.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import time
from pathlib import Path

CACHE_VERSION = "engine-cache/1"

_MODULE_DIR = Path(__file__).resolve().parent
# engine revision: all sources that participate in building these artifacts (content change → key change → automatic rebuild)
_REVISION_MODULES = (
    "mgbits.py", "mgscalar.py", "mgcontraction.py", "mgnetwork.py", "mgstate.py",
    "mgexperiment.py", "schedule_io.py", "derive_gpu.py", "history_batch.py",
    "torch_engine.py", "nvrtc_engine.py", "engine_cache.py",
)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_revision: str | None = None


def engine_revision() -> str:
    """Content fingerprint of the gpu_driver sources (engine revision); cached in-process."""
    global _revision
    if _revision is None:
        h = hashlib.sha256()
        for name in _REVISION_MODULES:
            h.update(name.encode())
            h.update(b"\0")
            p = _MODULE_DIR / name
            h.update(_sha_file(p).encode() if p.exists() else b"<missing>")
        _revision = h.hexdigest()[:16]
    return _revision


def enabled() -> bool:
    """Always on (config.driver.ENGINE_CACHE; zero env in effect)."""
    from route2production_gpu.config import defaults as D

    return bool(D.ENGINE_CACHE)


_cache_root: Path | None = None


def set_cache_root(path) -> None:
    """The entry point sets the cache root (must be called before the first engine build)."""
    global _cache_root
    _cache_root = Path(path)


def cache_root() -> Path:
    if _cache_root is not None:
        return _cache_root
    from route2production_gpu.config import driver as _drv

    return _drv.engine_cache_dir(None)


def schedule_fingerprint(npz_path) -> str:
    """Schedule content fingerprint = byte sha256 of schedule.npz."""
    return _sha_file(Path(npz_path))


def cache_key(npz_path) -> str:
    """Schedule/program artifact key: CACHE_VERSION + engine revision + schedule fingerprint."""
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode())
    h.update(b"|")
    h.update(engine_revision().encode())
    h.update(b"|")
    h.update(schedule_fingerprint(npz_path).encode())
    return h.hexdigest()[:24]


def load_pickle(path: Path):
    """Read a pickle; any failure (missing file / corruption / version mismatch) returns None = miss → rebuild."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:  # noqa: BLE001 (any cache read failure counts as a miss)
        return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)  # Windows: atomic replace, safe against concurrent writers


def save_pickle(path: Path, obj) -> bool:
    """Serialize to disk; not serializable / write failure → False (never blocks the build, just no caching)."""
    try:
        blob = pickle.dumps(obj, protocol=4)
    except Exception:  # noqa: BLE001
        return False
    try:
        _atomic_write_bytes(path, blob)
        return True
    except OSError:
        return False


# ---- NVRTC kernel artifacts (CUBIN preferred, PTX fallback) -----------------------

def kernel_artifact_key(source: str, arch_bin: str) -> str:
    """Kernel artifact key: engine revision + target arch + sha256 of the generated source (a stronger
    content key than the schedule fingerprint -- the source is itself decided by the schedule content)."""
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode())
    h.update(b"|")
    h.update(engine_revision().encode())
    h.update(b"|")
    h.update(arch_bin.encode())
    h.update(b"|")
    h.update(hashlib.sha256(source.encode()).hexdigest().encode())
    return h.hexdigest()[:24]


def load_kernel_artifact(source: str, arch_bin: str):
    """→ (bytes, kind) | None (kind = 'cubin' | 'ptx')."""
    import json

    root = cache_root()
    key = kernel_artifact_key(source, arch_bin)
    meta_p = root / f"{key}.kern.json"
    bin_p = root / f"{key}.kern.bin"
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        blob = bin_p.read_bytes()
        if meta.get("kind") in ("cubin", "ptx") and meta.get("arch") == arch_bin:
            return blob, meta["kind"]
    except Exception:  # noqa: BLE001
        pass
    return None


def save_kernel_artifact(source: str, arch_bin: str, blob: bytes, kind: str) -> bool:
    import json

    root = cache_root()
    key = kernel_artifact_key(source, arch_bin)
    try:
        _atomic_write_bytes(root / f"{key}.kern.bin", blob)
        (root / f"{key}.kern.json").write_text(
            json.dumps({"kind": kind, "arch": arch_bin, "bytes": len(blob)}),
            encoding="utf-8",
        )
        return True
    except OSError:
        return False


# ---- cached schedule loading --------------------------------------------------------

_VOLATILE_SCHEDULE_ATTRS = ("_gpu_derive", "_history_batch", "_nvrtc_program")


def load_schedule_cached(path, timings: dict | None = None):
    """Cached ``load_schedule``: hit → deserialize; miss → build via load_schedule + persist.

    Returns (schedule, hit: bool). The schedule carries ``_engine_cache_key``
    (also set when built on a miss, for NvrtcProgram program-table cache addressing).
    """
    path = Path(path)
    t0 = time.perf_counter()
    key = cache_key(path) if enabled() else None
    sched = None
    hit = False
    if key is not None:
        cached = load_pickle(cache_root() / f"{key}.schedule.pkl")
        if cached is not None:
            sched, hit = cached, True
    if sched is None:
        from .schedule_io import load_schedule

        sched = load_schedule(path)
    for attr in _VOLATILE_SCHEDULE_ATTRS:
        if hasattr(sched, attr):
            delattr(sched, attr)  # live objects are never cached across processes
    sched._engine_cache_key = key
    if key is not None and not hit:
        save_pickle(cache_root() / f"{key}.schedule.pkl", sched)
    if timings is not None:
        timings["scheduleLoadSeconds"] = round(time.perf_counter() - t0, 3)
        timings["scheduleCacheHit"] = hit
    return sched, hit
