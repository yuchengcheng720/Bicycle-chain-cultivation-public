# -*- coding: utf-8 -*-
"""Content digests of the chunk npz files in a directory.

For every chunk file under ``<dir>`` compute ``seam.bench_store.chunk_digest`` and print one
``<name> <digest>`` line per file. Names are unified to ``chunk_{i:06d}``; a differing source
file name is annotated as ``# <source name>``.

- Only ``chunk_<digits>.npz`` counts; ``*.tmp.npz`` half-written files and other npz files
  (e.g. wave_reduced.npz) are listed as ``SKIP`` and not digested; the same i twice,
  a wrong field set or an unreadable file gives ``ERROR`` and exit code 1.

Usage::

    python -m route2production_gpu.tools.chunk_digest <dir> [--recursive]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from route2production_gpu import _paths

CHUNK_RE = re.compile(r"^chunk_(\d+)\.npz$")


def unified_name(i: int) -> str:
    return f"chunk_{int(i):06d}"


def scan(root: Path, recursive: bool = False) -> tuple[list[str], int]:
    """-> (output lines, exit code)."""
    _paths.ensure_deps()
    import numpy as np  # noqa: PLC0415

    from route2production_gpu.seam.bench_store import StoreInvariantError, chunk_digest  # noqa: PLC0415

    files = sorted(root.rglob("*.npz") if recursive else root.glob("*.npz"))
    chunks: dict[int, list[Path]] = {}
    lines, rc = [], 0
    for p in files:
        m = CHUNK_RE.match(p.name)
        if m is None:
            lines.append(f"SKIP {p.relative_to(root)}")
            continue
        chunks.setdefault(int(m.group(1)), []).append(p)
    for i in sorted(chunks):
        name = unified_name(i)
        ps = chunks[i]
        if len(ps) > 1:
            lines.append(f"ERROR {name} duplicate: {[str(q.relative_to(root)) for q in ps]}")
            rc = 1
            continue
        p = ps[0]
        try:
            with np.load(p, allow_pickle=False) as z:
                dg = chunk_digest(z)
        except (StoreInvariantError, OSError, ValueError) as e:
            lines.append(f"ERROR {name} {type(e).__name__}: {e}")
            rc = 1
            continue
        src = str(p.relative_to(root))
        lines.append(f"{name} {dg}" + ("" if src == name + ".npz" else f"  # {src}"))
    return lines, rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Content digests of chunk npz files (name digest)")
    ap.add_argument("dir", type=Path)
    ap.add_argument("--recursive", action="store_true", help="recurse into subdirectories (the same i twice is an error)")
    a = ap.parse_args(argv)
    if not a.dir.is_dir():
        print(f"ERROR not a directory: {a.dir}", file=sys.stderr)
        return 2
    lines, rc = scan(a.dir, a.recursive)
    for ln in lines:
        print(ln)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
