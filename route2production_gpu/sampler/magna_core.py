# -*- coding: utf-8 -*-
"""Loading of the patched magna core (bc.selmany3 + v5 series).

- The core directory is fixed to ``<pkg root>/<config.driver.MAGNA_CORE_RELDIR>``; build it
  there with ``vendor/magna/build_native.sh`` (full SERIES chain, default v5). There is no env
  fallback: production accepts exactly this core; a missing or unreadable core is a hard error.
- ``sys.path`` is never touched: ``importlib`` registers the ``magna`` package into
  ``sys.modules`` by file location, so any later ``import magna`` resolves to it.
- Acceptance of a locally rebuilt core is the bitwise wave replay (see the package README),
  not a pinned sha256; the actual sha is recorded in the build fingerprint.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

from route2production_gpu.config import defaults as D
from route2production_gpu.config.driver import pkg_path


class MagnaCoreError(RuntimeError):
    """Core missing, duplicated, unreadable, or a foreign magna already imported."""


def core_dir() -> Path:
    return pkg_path(D.MAGNA_CORE_RELDIR)


def native_so(core: Path | None = None) -> Path:
    pkg = (core or core_dir()) / "magna"
    sos = sorted(pkg.glob("_native*.so"))
    if not sos:
        raise MagnaCoreError(f"no _native*.so under {pkg}; build the patched core first (vendor/magna/build_native.sh)")
    if len(sos) > 1:
        raise MagnaCoreError(f"multiple _native*.so under {pkg}: {[p.name for p in sos]}; refusing to guess")
    return sos[0]


def so_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_so(core: Path | None = None) -> str:
    """Return the full sha256 of the core .so (diagnostic only).

    A locally rebuilt core is accepted by the bitwise wave replay (see the
    package README), not by a pinned sha256: a different compiler or CPU is
    expected to give a different, still valid, core.
    """
    return so_sha256(native_so(core))


def load_magna(core: Path | None = None):
    """Register the patched-core ``magna`` package into ``sys.modules`` and return it (idempotent).

    An already-imported magna from another location raises MagnaCoreError (guards against a
    different magna copy shadowing the patched core).
    """
    core = Path(core or core_dir()).resolve()
    pkgdir = core / "magna"
    init = pkgdir / "__init__.py"
    mod = sys.modules.get("magna")
    if mod is not None:
        got = Path(getattr(mod, "__file__", "") or "").resolve()
        if got != init:
            raise MagnaCoreError(f"a magna from elsewhere was already imported ({got}), expected {init}; load_magna must run before any import magna")
        return mod
    if not init.is_file():
        raise MagnaCoreError(f"patched core missing: {init}; build it with vendor/magna/build_native.sh")
    spec = importlib.util.spec_from_file_location("magna", init, submodule_search_locations=[str(pkgdir)])
    if spec is None or spec.loader is None:
        raise MagnaCoreError(f"cannot build an import spec for {init}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["magna"] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop("magna", None)
        raise
    return mod


def build_fingerprint_part(core: Path | None = None) -> dict:
    """The magna part of the build fingerprint (record only, never enforced)."""
    so = native_so(core)
    sha = so_sha256(so)
    info = so.parent / "BUILD_INFO.txt"
    return {"magna_so_sha256": sha,
            "magna_so_name": so.name,
            "magna_build_info": info.read_text(encoding="utf-8") if info.is_file() else None}
