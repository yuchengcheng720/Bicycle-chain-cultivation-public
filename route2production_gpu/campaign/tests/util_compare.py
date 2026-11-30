# -*- coding: utf-8 -*-
"""Deep numeric comparison utility: the campaign hieragg final summary vs the settle full-concatenation summary.

Walks the JSON tree key by key: integers/booleans/strings must be **exactly equal**; floats allow 0 (bitwise)
first, reporting details beyond the tolerance. Returns (n_exact, n_float, max_abs, max_rel, [diff details]).
"""
from __future__ import annotations

import math


def _walk(a, b, path: str, out: list, tol_abs: float, tol_rel: float, stats: dict,
          ignore_keys: tuple = ()):
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        out.append(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
        return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in ignore_keys:
                continue
            if k not in a:
                out.append(f"{path}.{k}: only on the settle side ({b[k]!r})")
            elif k not in b:
                out.append(f"{path}.{k}: only on the hieragg side ({a[k]!r})")
            else:
                _walk(a[k], b[k], f"{path}.{k}", out, tol_abs, tol_rel, stats, ignore_keys)
        return
    if isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{i}]", out, tol_abs, tol_rel, stats, ignore_keys)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        stats["exact" if a == b else "bad"] += 0
        if a != b:
            out.append(f"{path}: {a!r} ≠ {b!r}(bool)")
        else:
            stats["exact"] += 1
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a == b:                                       # includes int==float exact; NaN==NaN is False
            if not (isinstance(a, float) and math.isnan(a)):
                stats["exact"] += 1
            else:
                stats["nan"] += 1
            return
        if isinstance(a, float) or isinstance(b, float):
            fa, fb = float(a), float(b)
            if math.isnan(fa) and math.isnan(fb):
                stats["nan"] += 1
                return
            d = abs(fa - fb)
            rel = d / max(abs(fa), abs(fb), 1e-300)
            stats["float"] += 1
            stats["max_abs"] = max(stats["max_abs"], d)
            stats["max_rel"] = max(stats["max_rel"], rel)
            if d > tol_abs and rel > tol_rel:
                out.append(f"{path}: {a!r} ≠ {b!r}(Δ={d:g}, rel={rel:g})")
            return
        out.append(f"{path}: {a!r} ≠ {b!r}(int)")
        return
    if a != b:
        out.append(f"{path}: {a!r} ≠ {b!r}")


def compare_json(a: dict, b: dict, *, tol_abs: float = 0.0, tol_rel: float = 0.0,
                 ignore_keys: tuple = ()) -> dict:
    """a = hieragg, b = settle (reporting convention). tol=0 => floats must also match bitwise.
    ignore_keys: keys dropped by **key name** on the top-level recursive path (e.g. the settle-only "partial" field, which hieragg does not have)."""
    out: list = []
    stats = {"exact": 0, "float": 0, "nan": 0, "max_abs": 0.0, "max_rel": 0.0}
    _walk(a, b, "", out, tol_abs, tol_rel, stats, ignore_keys)
    return {"diffs": out, **stats}
