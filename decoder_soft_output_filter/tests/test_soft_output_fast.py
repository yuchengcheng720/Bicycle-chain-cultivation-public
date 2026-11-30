# -*- coding: utf-8 -*-
"""End-to-end gate for the SoftOutputDecoder fast backend (relay_bp_bc per-syndrome seeding + the
whole-row LRU cache).

Syndromes come from the relay_bp_bc corpus fixture (the route-1 default BC(3,7) circuit that also
generated it; all four groups are included, so duplicate rows, unconverged rows with g_eff=-inf and
heavy rows occur); the circuit is rebuilt from the switching module's routes.route1 and the Relay
parameters are the production BC(3,7) set.

Gates:
1. Scheduling independence: one whole-batch decode == per-row decodes == shuffled decode == split
   batches - every per-row field of decode() bitwise equal (dtype, shape, bytes; floats compared by
   bytes, nan / -inf included). Each scheme uses a fresh decoder with the whole-row cache off.
2. Cache independence: whole-row cache off (0) / tiny (3, frequent LRU evictions) / large (default),
   first all-miss / then all-hit - outputs bitwise equal; the hit statistics are self-consistent.
3. Field completeness: decode_unique's per-row fields = ROW_FIELDS (the whole-row cache misses no
   field); the default backend is fast; the seed is the run-level seed; re-binding the Relay of a
   fast decoder makes decode raise; invalid constructor arguments raise ValueError.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent
SWITCHING = MODULE_ROOT.parent / "switching"
for _p in (str(MODULE_ROOT), str(HERE), str(SWITCHING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

pytest.importorskip("relay_bp_bc")

from soft_output_decoder import ROW_FIELDS, SoftOutputDecoder  # noqa: E402

RUN_SEED = 20261020


@pytest.fixture(scope="module")
def v1():
    """(switch, relay_kwargs, dets): all corpus syndrome rows with the first rows repeated (duplicates),
    on the route-1 default circuit, with the production BC(3,7) Relay parameters."""
    from routes.route1 import build_route1
    from _vendor.relay_core import production_relay_kwargs
    from relay_bc_corpus import load_inputs
    inp = load_inputs()
    sw = build_route1(p=1e-3, version="stim")
    dets = np.concatenate([inp["det"], inp["det"][:18]])
    return sw, dict(production_relay_kwargs("BC(3,7)")), dets


def _fast(v1, **kw):
    sw, rk, _ = v1
    return SoftOutputDecoder(sw, seed=RUN_SEED, relay_kwargs=rk, relay_backend="fast", **kw)


def _assert_rows_equal(a: dict, b: dict, tag: str) -> None:
    for k in ROW_FIELDS:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.dtype == y.dtype and x.shape == y.shape, f"{tag} {k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}"
        assert x.tobytes() == y.tobytes(), f"{tag} {k}: not bitwise equal"


def _stack(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in ROW_FIELDS}


@pytest.fixture(scope="module")
def reference(v1):
    """One whole-batch decode (fresh decoder, whole-row cache off)."""
    dec = _fast(v1, row_cache_size=0)
    out = dec.decode(v1[2])
    assert dec.row_cache_stats["hits"] == 0 and dec.cache_info()["row"]["entries"] == 0
    return out


def test_reference_coverage(v1, reference):
    """Coverage of the used syndromes: duplicate rows, converged and non-converged (g_eff=-inf),
    finite gaps, non-zero iteration counts."""
    dets = v1[2]
    assert reference["num_unique"] < len(dets)
    assert np.isneginf(reference["g_eff"]).any() and np.isfinite(reference["gap"]).any()
    assert (reference["iterations"] > 0).any()
    assert set(ROW_FIELDS) <= set(reference)


def test_fast_rowwise_shuffled_split_equal(v1, reference):
    dets = v1[2]
    n = len(dets)
    # per-row decodes
    dec = _fast(v1, row_cache_size=0)
    rows = _stack([dec.decode(dets[j:j + 1]) for j in range(n)])
    _assert_rows_equal(reference, rows, "rowwise")
    # shuffled decode
    perm = np.random.default_rng(5).permutation(n)
    shuf = _fast(v1, row_cache_size=0).decode(dets[perm])
    inv = np.empty(n, np.int64)
    inv[perm] = np.arange(n)
    _assert_rows_equal(reference, {k: shuf[k][inv] for k in ROW_FIELDS}, "shuffled")
    # three batches in reverse order (batch composition and order both change)
    dec = _fast(v1, row_cache_size=0)
    order = np.arange(n)[::-1]
    parts = [dec.decode(dets[idx]) for idx in np.array_split(order, 3)]
    got = _stack(parts)
    _assert_rows_equal(reference, {k: got[k][::-1] for k in ROW_FIELDS}, "reversed split")


def test_fast_row_cache_invariance(v1, reference):
    dets = v1[2]
    n = len(dets)
    # large cache: first pass all misses, second pass all hits; both bitwise equal to the reference
    dec = _fast(v1)
    a = dec.decode(dets)
    st = dict(dec.row_cache_stats)
    assert st["hits"] == 0 and st["misses"] == a["num_unique"]
    b = dec.decode(dets)
    assert dec.row_cache_stats["hits"] == a["num_unique"] and dec.row_cache_stats["misses"] == st["misses"]
    sec_before = dict(dec.cache_stats)
    _assert_rows_equal(reference, a, "large cache first pass")
    _assert_rows_equal(reference, b, "large cache hit pass")
    assert dec.cache_stats == sec_before          # all-hit passes do not enter Relay / BP-OSD
    # tiny cache (3 entries): 7 batches, each decoded twice - frequent evictions, the second pass
    # hits only the 3 most recent entries (partial hits)
    dec = _fast(v1, row_cache_size=3)
    first, second = [], []
    for idx in np.array_split(np.arange(n), 7):
        first.append(dec.decode(dets[idx]))
        second.append(dec.decode(dets[idx]))
    _assert_rows_equal(reference, _stack(first), "small cache first pass")
    _assert_rows_equal(reference, _stack(second), "small cache partial hits")
    info = dec.cache_info()["row"]
    assert info["entries"] == 3 and info["evictions"] > 0 and info["hits"] > 0


def test_field_sets_and_default_backend(v1):
    from _vendor.relay_fast import FastRelayDecoder

    sw, rk, dets = v1
    fast = _fast(v1, row_cache_size=0)
    assert isinstance(fast.relay, FastRelayDecoder) and fast.relay.cache_size == 0
    assert set(fast.decode_unique(dets[:3])) == set(ROW_FIELDS)
    r = fast.decode(dets[:5])
    assert set(r) == set(ROW_FIELDS) | {"num_unique"}
    dflt = SoftOutputDecoder(sw, seed=RUN_SEED, relay_kwargs=rk)     # no backend argument = fast, seed = run-level seed
    assert dflt.relay_backend == "fast" and isinstance(dflt.relay, FastRelayDecoder)
    assert dflt.relay.run_seed == RUN_SEED and dflt.row_cache_size > 0
    dflt.relay = object()      # the fast backend must not be re-bound to another Relay
    with pytest.raises(TypeError):
        dflt.decode(dets[:2])
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, relay_backend="nope")
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, backend="mle", relay_backend="legacy")
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, backend="mle", relay_backend="fast")
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, seed=-1, relay_kwargs=rk, relay_backend="fast")
    with pytest.raises(ValueError):
        _fast(v1, row_cache_size=-1)
