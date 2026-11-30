# -*- coding: utf-8 -*-
"""Two identity layers.

A layer = algorithmic identity: decides whether two products may be merged; must match item-by-item
across machines. Everything comes from **the package itself and the campaign config**; no env is read:
  - package_code_sha: the package's *.py *.cu *.cpp *.h *.sh (excluding the directories of
    config.campaign.PACKAGE_CODE_EXCLUDE: docs/ tests/ campaign/tests/, plus one directory name kept
    equal to the production value), sorted by relative path, each fed as "path + NUL + content" into a total sha;
  - defaults: the canonical JSON of all uppercase constants of config.defaults plus its sha;
  - deps_code: per-file shas of the settle dependencies (switching, decoder_soft_output_filter, magna_accel/to_magna.py),
    taken from run_formal.code_sha256(2, "T");
  - assets: per-file shas of the circuit/DEM/data/schedule assets under assets/ (minus
    config.campaign.IDENTITY_ASSET_EXCLUDE), plus a separate dem_lprime_sha256;
  - counting: the counting conventions (CHUNK_FIELDS, NONDETERMINISTIC_FIELDS, iteration counting);
  - shots_per_chunk;
  - seed_domain: seed_base, chunks_per_wave, makeup offsets and segments, the seed rule.
  core_sha = the sha of everything except seed_domain (a bench process does not know seed_base and can only self-compute up to core);
  algo_sha = the total sha of everything.

B layer = build fingerprint: .so sha, torch/triton/nvcc/driver versions, GPU model, hostname. Recorded only, never blocking.
torch is imported only when already loaded by this process (inside bench) or with an explicit probe_torch=True; anything unavailable is recorded as null.
"""
from __future__ import annotations

import enum
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path, PurePath

from route2production_gpu import _paths
from route2production_gpu.config import campaign as C

# =====================================================================================
# Canonical JSON (the single serialization convention for A-layer digests)
# =====================================================================================


def canonical(obj, _key: str = "") -> object:
    """Normalize a constant value into a JSON-serializable, machine-independent form. Unknown types raise TypeError (naming the key)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return {"__float__": repr(obj)}
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": bytes(obj).hex()}
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            ks = k if isinstance(k, str) else f"__{type(k).__name__}__:{k!r}"
            out[ks] = canonical(v, f"{_key}.{ks}")
        return out
    if isinstance(obj, (list, tuple)):
        return [canonical(v, f"{_key}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (set, frozenset)):
        items = [canonical(v, _key) for v in obj]
        return {"__set__": sorted(items, key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(obj, PurePath):
        raise TypeError(f"constant {_key} is a path {obj!r}: paths vary per machine and cannot enter the A layer (use a package-relative string)")
    if hasattr(obj, "dtype") and hasattr(obj, "tolist"):          # numpy scalar/array
        return {"__ndarray__": str(obj.dtype), "v": canonical(obj.tolist(), _key)}
    if isinstance(obj, enum.Enum):
        return canonical(obj.value, _key)
    raise TypeError(f"constant {_key} of type {type(obj).__name__} has no canonical JSON form")


def canonical_json(obj) -> str:
    return json.dumps(canonical(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# =====================================================================================
# A-layer components
# =====================================================================================
def _package_code_files(root: Path) -> list[tuple[str, Path]]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Build artifact directories (_build/ at any level, e.g. sampler/_build/core, the package-root _build/kernels)
        # and symlinks are never counted, otherwise the sha would drift after a build
        dirnames[:] = sorted(d for d in dirnames
                             if d not in C.PACKAGE_CODE_PRUNE_DIRS and not (Path(dirpath) / d).is_symlink())
        for fn in filenames:
            if not fn.endswith(C.PACKAGE_CODE_EXTS):
                continue
            p = Path(dirpath) / fn
            if p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            if any(rel.startswith(x) for x in C.PACKAGE_CODE_EXCLUDE):
                continue
            out.append((rel, p))
    out.sort(key=lambda t: t[0])
    return out


def package_code_scan(root: Path | None = None) -> tuple[str, dict[str, str]]:
    """-> (total sha, {relative path: file content sha}). Total sha: sorted,
    each fed as "path + NUL + content". Per-file shas are for locating differences only."""
    root = Path(root) if root is not None else _paths.PKG_ROOT
    h = hashlib.sha256()
    files = {}
    for rel, p in _package_code_files(root):
        data = p.read_bytes()
        h.update(rel.encode("utf-8") + b"\0" + data)
        files[rel] = hashlib.sha256(data).hexdigest()
    return h.hexdigest(), files


def package_code_sha(root: Path | None = None) -> str:
    """Total sha of the package code (an A-layer component)."""
    return package_code_scan(root)[0]


def defaults_constants(module=None) -> dict:
    """All uppercase constants of config.defaults (canonicalized). module is injectable (tests)."""
    if module is None:
        from route2production_gpu.config import defaults as module      # noqa: PLC0415
    out = {}
    for k in sorted(dir(module)):
        if k.startswith("_") or k != k.upper() or not any(c.isalpha() for c in k):
            continue
        v = getattr(module, k)
        if callable(v) or type(v).__name__ == "module":
            continue
        out[k] = canonical(v, k)
    return out


def deps_code_sha() -> dict[str, str]:
    """Per-file shas of the settle dependencies (the switching/decoder/to_magna covered by run_formal.code_sha256(2, "T"))."""
    _paths.ensure_deps()
    from run import run_formal                                        # noqa: PLC0415
    return dict(sorted(run_formal.code_sha256(2, "T").items()))


def assets_sha(root: Path | None = None) -> tuple[dict[str, str], str | None]:
    """-> ({assets relative path: sha}, dem_lprime_sha256 or None)."""
    root = Path(root) if root is not None else _paths.ASSETS
    files = {}
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            if rel in C.IDENTITY_ASSET_EXCLUDE:
                continue
            files[rel] = sha256_file(p)
    dem = None
    meta = root / "relay_out" / "meta.json"
    if meta.is_file():
        try:
            dem = json.loads(meta.read_text(encoding="utf-8")).get("dem_lprime_sha256")
        except (OSError, ValueError):
            dem = None
    return files, dem


def counting_basis() -> dict:
    _paths.ensure_deps()
    from run.route2_magna import CHUNK_FIELDS, NONDETERMINISTIC_FIELDS   # noqa: PLC0415
    return {"chunk_fields": list(CHUNK_FIELDS),
            "nondeterministic_fields": list(NONDETERMINISTIC_FIELDS),
            "iteration_count_basis": C.ITER_COUNT_BASIS}


def _cfg_get(cfg, key: str):
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        return cfg.get(key)
    return getattr(cfg, key, None)


def _req_int(cfg, key: str) -> int:
    v = _cfg_get(cfg, key)
    if v is None:
        raise ValueError(f"algorithmic identity needs the campaign config key {key} (no default)")
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"campaign config key {key} must be an integer, got {v!r}")
    return int(v)


def algo_core_identity(shots_per_chunk: int, *, package_root: Path | None = None,
                       assets_root: Path | None = None, defaults_module=None) -> dict:
    """The part of the A layer that does not depend on the campaign seed domain (what a bench process can self-compute), with core_sha."""
    if isinstance(shots_per_chunk, bool) or not isinstance(shots_per_chunk, int) or shots_per_chunk <= 0:
        raise ValueError(f"shots_per_chunk must be a positive integer, got {shots_per_chunk!r}")
    pkg_sha, pkg_files = package_code_scan(package_root)
    consts = defaults_constants(defaults_module)
    deps = deps_code_sha()
    assets, dem = assets_sha(assets_root)
    core = {"schema": C.IDENTITY_SCHEMA,
            "package_code_sha": pkg_sha, "package_files": pkg_files,
            "defaults": consts, "defaults_sha": sha256_text(canonical_json(consts)),
            "deps_code": deps, "deps_code_sha": sha256_text(canonical_json(deps)),
            "assets": assets, "assets_sha": sha256_text(canonical_json(assets)),
            "dem_lprime_sha256": dem,
            "counting": counting_basis(),
            "shots_per_chunk": int(shots_per_chunk)}
    core["core_sha"] = sha256_text(canonical_json(core))
    return core


def seed_domain(campaign_cfg) -> dict:
    return {"seed_base": _req_int(campaign_cfg, "seed_base"),
            "chunks_per_wave": _req_int(campaign_cfg, "chunks_per_wave"),
            "wave_seed_rule": C.WAVE_SEED_RULE,
            "makeup_seed_offset": C.MAKEUP_SEED_OFFSET,
            "makeup_slot_stride": C.MAKEUP_SLOT_STRIDE,
            "makeup_wave_id_rule": C.MAKEUP_WAVE_ID_RULE}


def algo_identity(campaign_cfg, *, package_root: Path | None = None,
                  assets_root: Path | None = None, defaults_module=None) -> dict:
    """A layer. campaign_cfg: a CampaignConfig or a mapping with seed_base/
    shots_per_chunk/chunks_per_wave; seed_base has no default and its absence is a ValueError. Returns a dict with core_sha and algo_sha."""
    dom = seed_domain(campaign_cfg)
    core = algo_core_identity(_req_int(campaign_cfg, "shots_per_chunk"), package_root=package_root,
                              assets_root=assets_root, defaults_module=defaults_module)
    out = {**core, "seed_domain": dom}
    out["algo_sha"] = sha256_text(canonical_json({k: v for k, v in out.items() if k != "algo_sha"}))
    return out


#: Components named item-by-item when comparing A layers (used to list differences when algo_sha differs)
A_COMPONENTS = ("schema", "package_code_sha", "package_files", "defaults", "deps_code", "assets",
                "dem_lprime_sha256", "counting", "shots_per_chunk", "seed_domain", "core_sha")


def algo_diffs(a: dict | None, b: dict | None) -> list[str]:
    """Differences of two A layers (empty = identical, mergeable). Equal algo_sha means identical; otherwise each component is named."""
    if a is None or b is None:
        return ["missing A-layer identity record (identity.json / manifest.identity)"]
    if a.get("algo_sha") == b.get("algo_sha") and a.get("algo_sha"):
        return []
    out = []
    for k in A_COMPONENTS:
        va, vb = a.get(k), b.get(k)
        if va == vb:
            continue
        if isinstance(va, dict) and isinstance(vb, dict):
            ks = sorted(k2 for k2 in set(va) | set(vb) if va.get(k2) != vb.get(k2))
            out.append(f"algo.{k}: " + ", ".join(ks[:8]) + (" …" if len(ks) > 8 else ""))
        else:
            out.append(f"algo.{k}: {va!r} ≠ {vb!r}" if not isinstance(va, (dict, list)) else f"algo.{k}")
    if not out:
        out.append(f"algo.algo_sha: {a.get('algo_sha')} ≠ {b.get('algo_sha')}")
    return out


#: Components of the seed-independent core (what the bench records as manifest.identity.algo_core).
CORE_COMPONENTS = tuple(k for k in A_COMPONENTS if k != "seed_domain")


def core_of(algo: dict | None) -> dict | None:
    """The seed-independent core of a full A-layer record (drops seed_domain and algo_sha)."""
    if algo is None:
        return None
    return {k: v for k, v in algo.items() if k not in ("seed_domain", "algo_sha")}


def core_sha_ok(core: Mapping) -> bool:
    """True when core_sha is the digest of the recorded core components (same rule as algo_core_identity)."""
    body = {k: v for k, v in core.items() if k != "core_sha"}
    return bool(core.get("core_sha")) and sha256_text(canonical_json(body)) == core["core_sha"]


def core_diffs(a: dict | None, b: dict | None) -> list[str]:
    """Differences of two seed-independent cores (empty = same package, constants, dependencies,
    assets, counting basis and chunk size, hence mergeable). Equal core_sha means identical."""
    if a is None or b is None:
        return ["missing algorithm identity record (manifest.identity.algo_core)"]
    if a.get("core_sha") and a.get("core_sha") == b.get("core_sha"):
        return []
    out = []
    for k in CORE_COMPONENTS:
        va, vb = a.get(k), b.get(k)
        if va == vb:
            continue
        if isinstance(va, dict) and isinstance(vb, dict):
            ks = sorted(k2 for k2 in set(va) | set(vb) if va.get(k2) != vb.get(k2))
            out.append(f"algo_core.{k}: " + ", ".join(ks[:8]) + (" …" if len(ks) > 8 else ""))
        else:
            out.append(f"algo_core.{k}: {va!r} ≠ {vb!r}" if not isinstance(va, (dict, list)) else f"algo_core.{k}")
    if not out:
        out.append(f"algo_core.core_sha: {a.get('core_sha')} ≠ {b.get('core_sha')}")
    return out


# =====================================================================================
# B layer: build fingerprint (record only; anything unavailable is None, never an error)
# =====================================================================================
def _run(argv: list[str], timeout: float = 10.0) -> str | None:
    exe = shutil.which(argv[0])
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, *argv[1:]], capture_output=True, text=True, timeout=timeout,
                           check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _dist_version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version   # noqa: PLC0415
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    except Exception:                                                # noqa: BLE001
        return None


def _gpus_nvidia_smi() -> list[dict] | None:
    out = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,compute_cap",
                "--format=csv,noheader"])
    cols = ("index", "name", "driver_version", "compute_cap")
    if out is None:
        out = _run(["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"])
        cols = ("index", "name", "driver_version")
    if out is None:
        return None
    rows = []
    for line in out.splitlines():
        if line.strip():
            rows.append(dict(zip(cols, (x.strip() for x in line.split(",")))))
    return rows or None


def _torch_info(probe: bool) -> dict:
    info = {"torch": _dist_version("torch"), "torch_cuda": None, "cudnn": None, "torch_gpus": None}
    if "torch" not in sys.modules and not probe:
        return info
    try:
        import torch                                                  # noqa: PLC0415
    except Exception:                                                 # noqa: BLE001
        return info
    try:
        info["torch"] = str(torch.__version__)
        info["torch_cuda"] = getattr(torch.version, "cuda", None)
        info["cudnn"] = (torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
        if probe or torch.cuda.is_initialized():
            info["torch_gpus"] = [{"name": torch.cuda.get_device_name(i),
                                   "capability": list(torch.cuda.get_device_capability(i))}
                                  for i in range(torch.cuda.device_count())]
    except Exception:                                                 # noqa: BLE001
        pass
    return info


def _magna_native_so() -> dict | None:
    """sha of the magna._native .so: prefer the file already loaded by this process (inside bench = the patched devbuild), else locate via find_spec."""
    try:
        mod = sys.modules.get("magna")
        if mod is not None and getattr(mod, "__file__", None):
            pkg = Path(mod.__file__).resolve().parent
        else:
            import importlib.util                                     # noqa: PLC0415
            spec = importlib.util.find_spec("magna")
            if spec is None or not spec.origin:
                return None
            pkg = Path(spec.origin).resolve().parent
        sos = sorted(pkg.glob("_native*.so")) + sorted(pkg.glob("_native*.pyd"))
        return {p.name: sha256_file(p) for p in sos} or None
    except Exception:                                                 # noqa: BLE001
        return None


def build_fingerprint(*, extra_so: list | tuple | None = None, probe_torch: bool = False,
                      package_root: Path | None = None) -> dict:
    """B layer. extra_so: extension .so paths actually loaded by the caller (e.g. the relay_native
    extension), each recorded with its sha. Contains no timestamp: two calls on one machine and one build give the same result (easy dedup)."""
    root = Path(package_root) if package_root is not None else _paths.PKG_ROOT
    so = {}
    try:
        for p in sorted(root.rglob("*.so")):
            so[p.relative_to(root).as_posix()] = sha256_file(p)
    except OSError:
        pass
    for p in extra_so or ():
        try:
            so[str(p)] = sha256_file(Path(p))
        except OSError:
            so[str(p)] = None
    nvcc = _run(["nvcc", "--version"])
    nvcc_line = None
    if nvcc:
        lines = [x for x in nvcc.splitlines() if "release" in x]
        nvcc_line = lines[-1].strip() if lines else nvcc.strip().splitlines()[-1]
    fp = {"schema": C.BUILD_SCHEMA,
          "hostname": platform.node() or None,
          "platform": platform.platform(),
          "python": sys.version.split()[0],
          "numpy": _dist_version("numpy"),
          **_torch_info(probe_torch),
          "triton": _dist_version("triton"),
          "nvcc": nvcc_line,
          "gpus": _gpus_nvidia_smi(),
          "magna_native_so_sha256": _magna_native_so(),
          "so_sha256": so or None}
    return fp


def build_sha(fp: dict) -> str:
    return sha256_text(canonical_json(fp))


def build_diffs(builds: Mapping) -> list[str]:
    """Per-key differences among several B layers ({build_sha: {"fingerprint": ..., "sources": [...]}}) - report only."""
    fps = [(k, v.get("fingerprint", v)) for k, v in builds.items()]
    if len(fps) < 2:
        return []
    keys = sorted({k for _, f in fps for k in f})
    out = []
    for k in keys:
        vals = {json.dumps(canonical(f.get(k)), sort_keys=True) for _, f in fps}
        if len(vals) > 1:
            out.append(f"build.{k}: {len(vals)} distinct values")
    return out


# =====================================================================================
# Wave-directory identity record (identity.json next to a production wave; read by rollup/hieragg)
# =====================================================================================
def write_sidecar(run_dir: Path, algo: dict, build: dict, **extra) -> Path:
    p = Path(run_dir) / C.IDENTITY_SIDECAR
    obj = {"kind": "r2p_wave_identity", "algo": algo, "build": build, **extra}
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return p


def read_sidecar(run_dir: Path) -> dict | None:
    p = Path(run_dir) / C.IDENTITY_SIDECAR
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
