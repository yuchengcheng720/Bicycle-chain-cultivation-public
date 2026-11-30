"""Path bootstrap shared by every entry point (the only place sys.path is touched).

Repository layout: this package sits at the repository root beside its two
settle dependencies.

- PKG_ROOT:  <repo>/route2production_gpu
- CODE_ROOT: <repo>/  (must be on sys.path so ``import route2production_gpu`` works)
- Settle dependencies: <repo>/switching and <repo>/decoder_soft_output_filter
"""
from __future__ import annotations

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PKG_ROOT.parent
ASSETS = PKG_ROOT / "assets"
DEP_ROOTS = (CODE_ROOT / "switching", CODE_ROOT / "decoder_soft_output_filter")


def ensure_deps() -> None:
    """Insert CODE_ROOT and the two settle dependency roots into sys.path (idempotent)."""
    for p in (CODE_ROOT, *DEP_ROOTS):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
