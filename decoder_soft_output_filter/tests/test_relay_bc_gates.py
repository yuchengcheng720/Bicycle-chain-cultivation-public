# -*- coding: utf-8 -*-
"""Three gates for the relay_bp_bc fast build. Corpus and parameter sets: relay_bc_corpus.py.

Gate A (anchor to relay_bp 0.1.0): under the same row seed, the fast build's per-row decode ==
constructing a fresh relay_bp 0.1.0 RelayDecoderF32(seed=row seed) per row and decoding it alone:
decoding, predicted (A@decoding mod 2) and the f64 posteriors bitwise equal, converged equal;
iterations_raw - n_conv_legs == the 0.1.0 iteration count, and the externally visible
iterations (0.1.0 convention) == the 0.1.0 iteration count. Two parameter groups: prod (an intermediate BC(3,7)
parameter set frozen in the fixture, not the Table V parameters; all rows)
and alt (stop_nconv=1 early-return branch).
Gate B (bitwise vs the reference build): the fast build versus the reference build (0.2.2 + patches
0001-0002, no speedups, no LTO; the fixture comes from that build) - every field bitwise
equal on the same corpus: row seeds, observables, success, iterations_raw, num_conv_legs,
num_executed_sets, decoding_quality (f64 bytes), decoding, posteriors (first 4 rows whole bytes +
blake2b-128 digests for all rows). Three sub-corpora: prod / alt / f64.
Gate C (determinism): the same syndromes shuffled, re-batched, split across batches, with cache hits
and misses (including LRU evictions) and under 2 spawn workers - each syndrome's predicted /
converged / iterations / iterations_raw / n_conv_legs bitwise unchanged.

The fixtures are bitwise-equivalence gates: the expected values were produced with the un-accelerated
reference build (not shipped with this release) and must not be regenerated to accommodate new code.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.metadata as im
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import relay_bc_corpus as C  # noqa: E402

FAST_VERSION = "0.2.2+bc.fast1"
FAST_SO_SHA256 = "51a7644dd4e0721e1a2ad660b285981479ad924045125ca107dfafe3eae5ccea"
OLD_VERSION = "0.1.0"
OUT_KEYS = ("predicted", "converged", "iterations", "iterations_raw", "n_conv_legs")

pytest.importorskip("relay_bp_bc")


@functools.lru_cache(maxsize=None)
def fast_detailed(name: str) -> dict:
    """Fast build, decoded row by row (no cache, posteriors and decoding included); shared by gates A and B."""
    inp = C.load_inputs()
    rows, params, precision = C.subcorpus(name, inp)
    dec = C.make_decoder(params, precision=precision)
    r = dec.decode_uncached(inp["det"][rows], return_posteriors=True, return_decoding=True)
    r["rows"] = rows
    return r


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------
def test_installed_builds():
    """relay_bp_bc must be the vendored wheel of this platform: the installed extension module (Linux
    .so / Windows .pyd) matches VENDORED_BUILDS. On Linux the extension sha is additionally pinned to
    FAST_SO_SHA256 and relay_bp 0.1.0 must be present (the same-machine anchor of gate A); other
    platforms look up their VENDORED_BUILDS entry."""
    import platform

    from _vendor.relay_fast import installed_extension, vendored_build
    ver, ext, sha = installed_extension()
    assert ver == FAST_VERSION and ext is not None
    b = vendored_build()
    assert b is not None, f"no vendored relay_bp_bc build for {platform.system()} / this CPython"
    assert Path(ext).name == Path(b["ext"]).name and sha == b["ext_sha256"]
    if platform.system() == "Linux":
        assert sha == FAST_SO_SHA256
        try:
            old = im.version("relay-bp")
        except im.PackageNotFoundError:
            pytest.skip("relay-bp 0.1.0 not installed: the release requirements "
                        "ship only the fast wheel; gate A needs relay-bp 0.1.0")
        assert old == OLD_VERSION


def test_vendored_wheels_integrity():
    """The relay_bp_bc wheels of all platforms under the repository-root vendor/relay_bp_bc/wheels:
    file sha256, the extension-module path inside each wheel and its sha256 all equal VENDORED_BUILDS
    (platform-independent)."""
    import zipfile

    from _vendor.relay_fast import VENDORED_BUILDS
    wheels = C.MODULE_ROOT.parent / "vendor" / "relay_bp_bc" / "wheels"
    assert VENDORED_BUILDS[("Linux", "cp313")]["ext_sha256"] == FAST_SO_SHA256
    for key, b in VENDORED_BUILDS.items():
        w = wheels / b["wheel"]
        assert w.exists(), (key, w)
        assert _sha256(w) == b["wheel_sha256"], key
        with zipfile.ZipFile(w) as z:
            exts = [n for n in z.namelist() if Path(n).name.startswith("_relay_bp_bc")]
            assert exts == [b["ext"]], (key, exts)
            assert hashlib.sha256(z.read(b["ext"])).hexdigest() == b["ext_sha256"], key


def test_row_seed_pinned():
    """The row-seed definition is pinned (blake2b, determined by the run seed and the syndrome alone);
    changing the definition would change every decoded row of a given run seed."""
    from _vendor.relay_fast import row_seed, syndrome_key
    z = np.zeros(150, np.uint8)
    o = z.copy()
    o[[0, 7, 149]] = 1
    assert syndrome_key(o).hex() == "81000000000000000000000000000000000020"
    assert row_seed(20261020, syndrome_key(z), 150) == 10347975528066968518
    assert row_seed(20261020, syndrome_key(o), 150) == 5698631024663759781
    assert row_seed(0, syndrome_key(o), 150) == 5948666977465426709
    with pytest.raises(ValueError):
        row_seed(-1, b"", 150)


def test_corpus_coverage():
    """Coverage floors of the corpus (hard-coded, independent of the fixture)."""
    inp = C.load_inputs()
    g = inp["group"]
    assert inp["H"].shape == (150, 7482) and inp["A"].shape == (12, 7482)
    assert (g == 0).sum() == 1 and not inp["det"][g == 0].any()
    assert (g == 1).sum() >= 200 and (g == 2).sum() >= 30 and (g == 3).sum() >= 1
    assert len({r.tobytes() for r in inp["det"]}) == len(g)            # rows pairwise distinct
    r = fast_detailed("prod")
    assert (~r["converged"]).sum() >= 1                                 # non-converged rows exhausting all legs
    assert (r["num_executed_sets"] > 5).sum() >= 30                     # hard rows with non-converged legs
    assert r["iterations_raw"].max() >= 1000
    assert set(np.unique(r["n_conv_legs"])) >= {0, 5}
    a = fast_detailed("alt")
    assert set(np.unique(a["n_conv_legs"])) >= {0, 1}                   # stop_nconv=1 early-return branch


# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["prod", "alt"])
def test_gate_a_anchor_to_relay_bp_010(name):
    """Gate A: under the same row seed == a fresh 0.1.0 decoder per row (predicted and posteriors
    bitwise; old-convention iteration counts equal). Same-machine comparison, platform-independent;
    requires relay_bp 0.1.0 to be installed (skipped otherwise - it is not part of this release)."""
    relay_bp = pytest.importorskip("relay_bp")
    assert im.version("relay-bp") == OLD_VERSION
    inp = C.load_inputs()
    rows, params, precision = C.subcorpus(name, inp)
    assert precision == "f32"
    r = fast_detailed(name)
    H, A, P = inp["H"], inp["A"], inp["priors"]
    bad = []
    for j, i in enumerate(rows):
        old = relay_bp.RelayDecoderF32(H, P, **params, seed=int(r["seeds"][j]))
        x = old.decode_detailed(inp["det"][i])
        dec = np.asarray(x.decoding, np.uint8)
        pred_old = (A @ dec.astype(np.int64)) % 2
        post = np.asarray(x.posterior_ratios, np.float64)
        ok = (np.array_equal(dec, r["decoding"][j])
              and np.array_equal(pred_old.astype(np.uint8), r["predicted"][j])
              and post.tobytes() == np.ascontiguousarray(r["posterior_ratios"][j], np.float64).tobytes()
              and bool(x.success) == bool(r["converged"][j])
              and int(r["iterations_raw"][j]) - int(r["n_conv_legs"][j]) == int(x.iterations)
              and int(r["iterations"][j]) == int(x.iterations))
        if not ok:
            bad.append((int(i), int(x.iterations), int(r["iterations_raw"][j]), int(r["n_conv_legs"][j])))
    assert not bad, f"{len(bad)}/{len(rows)} rows differ from relay_bp 0.1.0, first: {bad[:5]}"
    # iteration-count difference = number of converged legs (not a constant): prod has both 5 and 0
    diff = r["iterations_raw"] - r["iterations"]
    assert np.array_equal(diff, r["n_conv_legs"])
    assert (r["n_conv_legs"] <= r["num_executed_sets"]).all()


# --------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _expected():
    z = np.load(C.EXPECTED_REF, allow_pickle=False)
    return {k: z[k] for k in z.files}


def test_gate_b_meta():
    e = _expected()
    meta = json.loads(str(e["meta"]))
    assert meta["ref_version"] == "0.2.2+bc.ref1"
    assert meta["inputs_sha256"] == _sha256(C.INPUTS)


@pytest.mark.parametrize("name", list(C.SUBCORPORA))
def test_gate_b_bitwise_vs_reference_build(name):
    """Gate B: the fast build vs the reference build (no speedup patches) - every field bitwise equal."""
    e = _expected()
    r = fast_detailed(name)
    assert np.array_equal(e[f"{name}_rows"], r["rows"])
    checks = {
        "seeds": (e[f"{name}_seeds"], r["seeds"]),
        "observables": (e[f"{name}_observables"], r["predicted"]),
        "success": (e[f"{name}_success"], r["converged"]),
        "iterations_raw": (e[f"{name}_iterations_raw"], r["iterations_raw"]),
        "num_conv_legs": (e[f"{name}_num_conv_legs"], r["n_conv_legs"]),
        "num_executed_sets": (e[f"{name}_num_executed_sets"], r["num_executed_sets"]),
        "quality": (e[f"{name}_quality"], r["decoding_quality"]),
        "decoding": (e[f"{name}_decoding_packed"], np.packbits(r["decoding"], axis=1, bitorder="little")),
        "post_digest": (e[f"{name}_post_digest"], C.post_digest(r["posterior_ratios"])),
        "post_full": (e[f"{name}_post_full"],
                      np.ascontiguousarray(r["posterior_ratios"][:C.N_POST_FULL], dtype="<f8")),
    }
    for key, (want, got) in checks.items():
        assert want.dtype == got.dtype and want.shape == got.shape, (key, want.dtype, got.dtype, want.shape, got.shape)
        assert want.tobytes() == got.tobytes(), f"{name}: field {key} differs from the reference build"


# --------------------------------------------------------------------------------------------
def _pool_rows():
    inp = C.load_inputs()
    g = inp["group"]
    idx = np.arange(g.shape[0])
    pool = np.concatenate([idx[g == 0], idx[g == 1][:40], idx[g == 2][:6]])
    other = idx[g == 1][100:110]
    return inp, pool, other


@functools.lru_cache(maxsize=1)
def _gate_c_reference():
    """Each syndrome decoded by its own fresh decoder, alone in its own batch (cache 0) = the reference."""
    inp, pool, other = _pool_rows()
    prm = inp["params"]["prod"]
    ref = {}
    for i in np.concatenate([pool, other]):
        r = C.make_decoder(prm).decode_batch(inp["det"][i:i + 1])
        ref[int(i)] = tuple(np.asarray(r[k][0]).tobytes() for k in OUT_KEYS)
    return ref


def _assert_same(seq, out, ref, label):
    for j, i in enumerate(seq):
        got = tuple(np.asarray(out[k][j]).tobytes() for k in OUT_KEYS)
        assert got == ref[int(i)], f"{label}: row {int(i)} (position {j}) differs"


def _sequence(rng, pool):
    seq = np.concatenate([pool, rng.choice(pool, 20)])
    return seq[rng.permutation(seq.shape[0])]


def test_gate_c_order_batches_cache():
    """Gate C (single process): shuffling, re-batching, batch splitting, cache hits / misses / evictions."""
    inp, pool, other = _pool_rows()
    prm = inp["params"]["prod"]
    det = inp["det"]
    ref = _gate_c_reference()
    rng = np.random.default_rng(20261020)
    seq = _sequence(rng, pool)
    n_unique = len(set(int(i) for i in seq))

    # (1) one batch, shuffled, with duplicates, no cross-call cache
    d = C.make_decoder(prm)
    out = d.decode_batch(det[seq])
    _assert_same(seq, out, ref, "one batch")
    assert out["num_unique"] == n_unique and d.stats["decoded"] == n_unique

    # (2) different batch composition: mixed with 10 other syndromes, reshuffled
    mix = np.concatenate([seq[:30], other])
    mix = mix[rng.permutation(mix.shape[0])]
    _assert_same(mix, C.make_decoder(prm).decode_batch(det[mix]), ref, "mixed batch")

    # (3) split into batches (sizes 1, 2, 3, 5, 8, ...)
    d = C.make_decoder(prm)
    start, size = 0, 1
    sizes = [1, 2, 3, 5, 8, 13, 21, 34]
    for size in sizes:
        part = seq[start:start + size]
        if part.size:
            _assert_same(part, d.decode_batch(det[part]), ref, f"split batch size {size}")
        start += size
    assert start >= seq.shape[0]

    # (4) cache: first pass all misses, second pass (reversed) all hits, output unchanged
    d = C.make_decoder(prm, cache_size=1000)
    _assert_same(seq, d.decode_batch(det[seq]), ref, "cache pass 1")
    decoded_1 = d.stats["decoded"]
    assert decoded_1 == n_unique and d.stats["cache_hits"] == 0
    rev = seq[::-1]
    _assert_same(rev, d.decode_batch(det[rev]), ref, "cache pass 2 (hits)")
    assert d.stats["decoded"] == decoded_1 and d.stats["cache_hits"] == n_unique
    info = d.cache_info()
    assert info["cache_entries"] == n_unique and info["evictions"] == 0

    # (5) small cache + many batches: hits and evictions interleaved, output unchanged
    d = C.make_decoder(prm, cache_size=5)
    for b in range(0, seq.shape[0], 9):
        part = seq[b:b + 9]
        _assert_same(part, d.decode_batch(det[part]), ref, "small cache")
    part = seq[:12]
    _assert_same(part, d.decode_batch(det[part]), ref, "small cache repeat")
    assert d.stats["evictions"] > 0 and d.stats["cache_hits"] > 0


def test_gate_c_two_workers():
    """Gate C (multiprocessing): 2 spawn workers each decoding half (interleaved split, several
    batches each) - bitwise equal to the reference."""
    inp, pool, other = _pool_rows()
    prm = inp["params"]["prod"]
    det = inp["det"]
    ref = _gate_c_reference()
    rng = np.random.default_rng(7)
    seq = _sequence(rng, pool)
    halves = [seq[0::2], seq[1::2]]
    jobs = []
    for h in halves:
        for b in range(0, h.shape[0], 11):
            jobs.append(h[b:b + 11])
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx, initializer=C.worker_init,
                             initargs=(str(C.MODULE_ROOT), str(HERE), prm, 64)) as ex:
        outs = list(ex.map(C.worker_decode, [det[j] for j in jobs]))
    for j, o in zip(jobs, outs):
        _assert_same(j, o, ref, "2 workers")


def test_run_seed_changes_seeds_not_semantics():
    """The run seed only seeds: a different run_seed -> different row seeds; two instances with the
    same run_seed -> identical row seeds and identical output."""
    from _vendor.relay_fast import FastRelayDecoder
    inp = C.load_inputs()
    rows = np.arange(5)
    d1 = C.make_decoder(inp["params"]["prod"])
    d2 = C.make_decoder(inp["params"]["prod"])
    d3 = FastRelayDecoder((inp["H"], inp["priors"], inp["A"]), run_seed=inp["run_seed"] + 1,
                          relay_kwargs=inp["params"]["prod"], cache_size=0)
    s1, s2, s3 = (d.seeds_for(inp["det"][rows]) for d in (d1, d2, d3))
    assert np.array_equal(s1, s2) and not np.array_equal(s1, s3)
    with pytest.raises(ValueError):
        FastRelayDecoder((inp["H"], inp["priors"], inp["A"]), run_seed=1,
                         relay_kwargs={**inp["params"]["prod"], "alpah": 1.0}, cache_size=0)
