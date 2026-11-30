# -*- coding: utf-8 -*-
"""Decode-stack static checks (pure CPU, no torch/triton import).

1. the .py files in scope read no env, do not modify sys.path, and use no relative imports;
2. no identifiers of non-production paths (comments/docstrings included; the banned words in this file are assembled from fragments so it does not contain them itself);
3. config.decode constants: __all__ all uppercase, no module exports, all canonicalizable by identity;
4. config/decode.py comment format (each exported constant assigned once, plain comments).

Run (from the repository root): python -m pytest route2production_gpu/tests/test_decode_static.py -q
"""
from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]

SCOPE = sorted(
    [p for d in ("relay", "osd", "sector") for p in (PKG / d).rglob("*.py")
     if "__pycache__" not in p.parts]
    + [PKG / "seam" / f for f in ("decode_seam.py", "decode_api.py", "pipeline_gpu.py")]
    + [PKG / "config" / "decode.py"]
    + sorted((PKG / "tests").glob("test_decode_*.py")))

_DEAD = [a + b for a, b in (
    ("RELAY_MSG", "_INT8"), ("RELAY_MSG", "_FP32"), ("msg", "_fp"), ("BP_MSG", "_ENC"),
    ("BP_FORCED", "_MERGE"), ("MAGNA_GE", "_FWD"), ("MAGNA_GE", "_V11"),
    ("OSD_TIE", "_NOSYNC"), ("BP_SKIP", "_NC"), ("RS_VAR", "_REPACK"), ("int8", "_msg"))]


def _rel(p: Path) -> str:
    return p.relative_to(PKG).as_posix()


def test_scope_nonempty():
    assert len(SCOPE) >= 12, [_rel(p) for p in SCOPE]
    for p in SCOPE:
        assert p.is_file(), p


@pytest.mark.parametrize("path", SCOPE, ids=_rel)
def test_no_env_no_syspath_no_relative_import(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in ("environ", "getenv") and getattr(node.value, "id", None) == "os":
                pytest.fail(f"{_rel(path)}:{node.lineno} reads env")
            if node.attr == "path" and getattr(node.value, "id", None) == "sys":
                pytest.fail(f"{_rel(path)}:{node.lineno} touches sys.path")
        if isinstance(node, ast.ImportFrom) and node.level:
            pytest.fail(f"{_rel(path)}:{node.lineno} relative import")
        if isinstance(node, ast.Import) and any(a.name == "os" for a in node.names):
            pytest.fail(f"{_rel(path)}:{node.lineno} import os")


@pytest.mark.parametrize("path", SCOPE, ids=_rel)
def test_no_dead_identifiers(path):
    text = path.read_text(encoding="utf-8")
    hits = [t for t in _DEAD if t in text]
    assert not hits, f"{_rel(path)} residue {hits}"


def test_config_decode_constants():
    from route2production_gpu.campaign.identity import canonical
    from route2production_gpu.config import decode as DC
    from route2production_gpu.config import defaults as D
    assert DC.__all__ and len(set(DC.__all__)) == len(DC.__all__)
    for name in DC.__all__:
        assert name == name.upper(), name
        v = getattr(DC, name)
        assert not isinstance(v, types.ModuleType) and not callable(v), name
        assert getattr(D, name) is v, name             # reachable via the aggregator and the same object
        canonical(v, name)                              # identity-canonicalizable
    pub = [k for k in vars(DC) if not k.startswith("_")]
    assert not [k for k in pub if isinstance(getattr(DC, k), types.ModuleType)]
    # production values (fma/wtree, iteration cap, gamma seed)
    assert (D.RELAY_FMA_MODE, D.RELAY_WTREE) == (3, 0)
    assert (D.OSD_GE_THREADS, D.OSD_GE_NATIVE_CHK) == (512, 32)
    assert D.RELAY_ITER_CAP == 10000 and D.RELAY_GAMMA_SEED == 12345
    assert D.RELAY_PROD_KW["dtype"] == "float32"
    # backend version equals the pipeline-side version (the two ends of the handshake)
    assert D.SEAM_BACKEND_VERSION == D.SEAM_DECODE_VERSION


def test_config_decode_comment_format():
    """Every exported constant is assigned exactly once; comments are plain explanations
    (no development-tree source anchors)."""
    import re
    text = (PKG / "config" / "decode.py").read_text(encoding="utf-8")
    assert not re.search(r"DECISIONS|\|\s*src:", text)
    src = text.splitlines()
    from route2production_gpu.config import decode as DC
    for name in DC.__all__:
        lines = [ln for ln in src if ln.startswith(f"{name} =")]
        assert len(lines) == 1, name

