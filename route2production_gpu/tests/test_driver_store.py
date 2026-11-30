# -*- coding: utf-8 -*-
"""Pure-CPU gates for bench persistence (seam/bench_store.py): the chunk content digest chunk_digest,
post-write re-verification, counting-histogram bin boundaries, rows selection, pre-write self-checks, and the wave_reduced.npz round trip (the storage rules and the content-digest definition).
No torch import.

Run (from the repository root): python -m pytest route2production_gpu/tests/test_driver_store.py -q
"""
from __future__ import annotations

import hashlib
import io
import time

import numpy as np
import pytest

from route2production_gpu import _paths

_paths.ensure_deps()

from route2production_gpu.config import defaults as D  # noqa: E402
from route2production_gpu.seam import bench_store as BS  # noqa: E402
from run.route2_magna import CHUNK_FIELDS  # noqa: E402

NR = 10
NSYN = 16
LAYER = np.repeat(np.arange(8, dtype=np.int32), 2)    # 16 detectors, layers 0..7


def _chunk(k=12, acc_pos=(1, 4, 5, 9), seed=0, nonzero=(0, 2)):
    """Build one real-format chunk via assemble_chunk. nonzero = positions in acc_pos with nonzero fail/rings."""
    rng = np.random.default_rng(seed)
    acc_pos = list(acc_pos)
    syns = np.zeros((k, NSYN), np.uint8)
    for i in range(k):
        if i not in acc_pos:
            syns[i, rng.integers(0, 8)] = 1                  # a bit in layers <= 3 -> rejected
    d_true = {}
    for i in acc_pos:
        d = np.zeros(NSYN, np.uint8)
        d[8 + int(rng.integers(0, 8))] = 1                    # bits only in layers >= 4 -> accepted
        d_true[i] = d
    n_acc = len(acc_pos)
    vals = np.zeros((n_acc, 2 + NR), np.float64)
    vals[:, 0] = 1.0
    tnorm = 1.0
    for j in range(n_acc):
        if j in nonzero:
            vals[j, 2:] = 1.0                                  # rings = 0
            vals[j, 2 + j % NR] = 0.8                          # one ring at 0.1
            vals[j, 1] = 1.0 - 0.1                             # fail = 0.1
        else:
            vals[j, 1] = 1.0
            vals[j, 2:] = 1.0                                  # fail = rings = 0
    dec = {"predicted": rng.integers(0, 2, (n_acc, 2 * NR)).astype(np.uint8),
           "g_eff": rng.normal(0, 5, n_acc), "gap": rng.normal(0, 1, n_acc),
           "g_eff_aug": rng.normal(0, 5, n_acc), "gap_aug": rng.normal(0, 1, n_acc),
           "q_balanced": rng.random(n_acc), "converged": np.ones(n_acc, bool),
           "decode_ok": np.ones(n_acc, bool), "iterations": np.arange(n_acc)}
    return BS.assemble_chunk(0, k, LAYER, syns, acc_pos, d_true, dec, vals, tnorm, NR, NSYN)


# ---------------------------------------------------------------- content digest
def _ref_digest(arr):
    """An independent restatement of the digest definition (not using bench_store), as the reference."""
    h = hashlib.md5()
    for f in CHUNK_FIELDS:
        a = np.ascontiguousarray(arr[f])
        h.update(f.encode() + b"\0" + a.dtype.str.encode() + repr(a.shape).encode() + b"\0" + a.tobytes())
    return h.hexdigest()


def test_chunk_digest_matches_reference_definition():
    arr = _chunk()
    assert BS.chunk_digest(arr) == _ref_digest(arr)
    rev = {k: arr[k] for k in reversed(list(arr))}           # insertion-order independent (fed in CHUNK_FIELDS order)
    assert BS.chunk_digest(rev) == BS.chunk_digest(arr)


def test_digest_same_content_written_at_different_times(tmp_path, monkeypatch):
    """The same content written at two different times digests identically; so does a different zip layout (compressed writes) - the digest sees content only.

    Note: on this stack (Python 3.13 zipfile.open writes a fixed 1980-01-01 timestamp) two np.savez calls
    already produce identical bytes; the digest's value is its independence from zip layout/library version, and that it computes one value for any npz with the same content."""
    arr = _chunk()
    monkeypatch.setattr(time, "time", lambda: 1_790_000_000.0)
    d1, g1 = BS.serialize_chunk(arr)
    (tmp_path / "a").mkdir()
    BS.write_bytes_atomic(tmp_path / "a" / "chunk_000000.npz", d1)
    monkeypatch.setattr(time, "time", lambda: 1_790_086_400.0 + 3.0)
    d2, g2 = BS.serialize_chunk(arr)
    (tmp_path / "b").mkdir()
    BS.write_bytes_atomic(tmp_path / "b" / "chunk_000000.npz", d2)
    np.savez_compressed(tmp_path / "c.npz", **arr)
    assert (tmp_path / "c.npz").read_bytes() != bytes(d1)
    assert g1 == g2 == d1.chunk_digest == d2.chunk_digest
    for f in (tmp_path / "a" / "chunk_000000.npz", tmp_path / "b" / "chunk_000000.npz", tmp_path / "c.npz"):
        with np.load(f) as z:
            assert BS.chunk_digest(z) == g1


def _flip_one_byte(arr, field, pos=0):
    out = {k: v.copy() for k, v in arr.items()}
    raw = out[field].view(np.uint8).reshape(-1)
    raw[pos] ^= 0x01
    return out


@pytest.mark.parametrize("field", ["fail_prob", "g_eff", "acc_dets_packed", "frame", "first_layer"])
def test_digest_changes_on_one_byte(field):
    arr = _chunk()
    assert BS.chunk_digest(_flip_one_byte(arr, field)) != BS.chunk_digest(arr)


def test_digest_sensitive_to_dtype_and_shape():
    arr = _chunk()
    a2 = dict(arr, iterations=arr["iterations"].view(np.uint32))
    assert BS.chunk_digest(a2) != BS.chunk_digest(arr)              # same bytes, different dtype
    a3 = dict(arr, fail_prob_rings=arr["fail_prob_rings"].reshape(arr["fail_prob_rings"].shape[::-1]))
    assert BS.chunk_digest(a3) != BS.chunk_digest(arr)              # same bytes, different shape


def test_digest_refuses_extra_or_missing_field():
    arr = _chunk()
    with pytest.raises(BS.StoreInvariantError, match="extra"):
        BS.chunk_digest(dict(arr, extra=np.zeros(1)))
    with pytest.raises(BS.StoreInvariantError, match="missing"):
        BS.chunk_digest({k: v for k, v in arr.items() if k != "weight"})


def test_full_mode_write_verifies_by_reload(tmp_path):
    arr = _chunk()
    data, dg = BS.serialize_chunk(arr)
    p = BS.chunk_path(tmp_path, 3)
    assert p.name == D.CHUNK_NAME_FMT.format(i=3) == "chunk_000003.npz"
    BS.write_bytes_atomic(p, data)                                  # automatic re-check (data.chunk_digest)
    BS.verify_chunk_file(p, dg)
    z = np.load(p)
    assert list(z.files) == list(arr)                               # source format: field insertion order unchanged
    for k in arr:
        assert z[k].dtype == arr[k].dtype and np.array_equal(z[k], arr[k], equal_nan=True)
    with pytest.raises(BS.StoreInvariantError):
        BS.verify_chunk_file(p, "0" * 32)
    q = BS.chunk_path(tmp_path, 4)
    with pytest.raises(BS.StoreInvariantError):                     # recorded value mismatch -> no final name, no tmp left
        BS.write_bytes_atomic(q, bytes(data), expect_digest="f" * 32)
    assert not q.exists() and not list(tmp_path.glob("*.tmp.npz"))


def test_chunk_digest_tool(tmp_path, capsys):
    from route2production_gpu.tools import chunk_digest as CD
    a0, a1 = _chunk(seed=0), _chunk(seed=1)
    np.savez(tmp_path / "chunk_0.npz", **a0)                        # chunk_{i} naming (also accepted)
    np.savez(tmp_path / "chunk_000001.npz", **a1)                   # this package's naming
    np.savez(tmp_path / "chunk_2.tmp.npz", **a1)                    # half-written: SKIP
    np.savez(tmp_path / "wave_reduced.npz", x=np.zeros(1))          # not a chunk: SKIP
    assert CD.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert f"chunk_000000 {BS.chunk_digest(a0)}  # chunk_0.npz" in out
    assert f"chunk_000001 {BS.chunk_digest(a1)}" in out
    assert sum(ln.startswith("SKIP") for ln in out) == 2
    np.savez(tmp_path / "chunk_000000.npz", **a0)                   # the same i twice -> ERROR
    assert CD.main([str(tmp_path)]) == 1
    (tmp_path / "chunk_000000.npz").unlink()
    np.savez(tmp_path / "chunk_7.npz", **dict(a0, extra=np.zeros(1)))   # one extra field -> ERROR
    assert CD.main([str(tmp_path)]) == 1
    assert any(ln.startswith("ERROR chunk_000007") for ln in capsys.readouterr().out.splitlines())


# ---------------------------------------------------------------- histogram binning
def test_hist_constants():
    assert D.HIST_LO == -48.0 and D.HIST_HI == 96.0 and D.HIST_STEP == 1 / 64
    assert D.HIST_NBINS == 9218


@pytest.mark.parametrize("v,b", [
    (-48.0, 1),                                   # exactly the lower bound -> first interior bin
    (float(np.nextafter(-48.0, -np.inf)), 0),     # just below the lower bound
    (-1e300, 0),
    (-np.inf, 0), (np.inf, 0), (np.nan, 0),       # non-finite always bin 0 (settle treats it as -inf)
    (96.0, 9217),                                 # exactly the upper bound -> overflow bin
    (1e300, 9217),
    (95.984375, 9216),                            # 96 - 1/64: the lower edge of the last interior bin
    (float(np.nextafter(96.0, -np.inf)), 9216),
    (0.0, 3073),                                  # (0+48)*64 = 3072 -> bin 3073
    (-1e-30, 3072),                               # a small negative rounding onto the bin edge must fall into the left bin
    (1e-30, 3073),
    (-47.984375, 2),
    (float(np.nextafter(-47.984375, -np.inf)), 1),
])
def test_hist_bin_edges(v, b):
    assert int(BS.hist_bins(np.array([v]))[0]) == b


def test_hist_bins_match_exact_edges_everywhere():
    """Every bin edge e_t = LO + t*STEP: e_t itself goes into bin t+1, nextafter(e_t, -inf) into bin t."""
    t = np.arange(0, D.HIST_NBINS - 1)
    e = D.HIST_LO + t * D.HIST_STEP
    assert np.array_equal(BS.hist_bins(e), t + 1)
    assert np.array_equal(BS.hist_bins(np.nextafter(e, -np.inf)), t)


def test_hist_counts_accepted_only():
    v = np.array([0.0, 0.0, np.nan, 5.0], np.float32)
    acc = np.array([True, False, True, True])
    h = BS.hist_counts(v, acc)
    assert h.dtype == np.uint64 and h.shape == (D.HIST_NBINS,)
    assert int(h.sum()) == 3 and h[0] == 1 and h[3073] == 1 and h[3073 + 5 * 64] == 1
    with pytest.raises(BS.StoreInvariantError):
        BS.hist_counts(v, acc[:3])


def test_first_layer_row_range():
    r = BS.first_layer_row(np.array([0, 3, 63, 3]))
    assert r.dtype == np.int64 and r.shape == (64,) and r[3] == 2 and r[63] == 1
    for bad in ([64], [-1]):
        with pytest.raises(BS.StoreInvariantError):
            BS.first_layer_row(np.array(bad))


# ---------------------------------------------------------------- rows selection
def test_row_mask_condition():
    arr = {"accepted": np.array([1, 1, 1, 0, 1], bool),
           "fail_prob": np.array([0.0, 0.2, 0.0, 0.0, -0.0]),
           "fail_prob_rings": np.array([[0, 0], [0.1, 0], [0, 0.3], [0, 0], [0, 0]], np.float64)}
    assert BS.row_mask(arr).tolist() == [False, True, True, False, False]


def test_select_rows_alignment():
    arr = _chunk(k=12, acc_pos=(1, 4, 5, 9), nonzero=(0, 2))   # selects shots 1, 5
    rows = BS.select_rows(arr, 7, CHUNK_FIELDS)
    assert rows["__index"].tolist() == [1, 5] and rows["__chunk"].tolist() == [7, 7]
    for f in CHUNK_FIELDS:
        if f == "acc_dets_packed":
            assert np.array_equal(rows[f], arr[f][[0, 2]])       # acceptance ranks 0, 2
        else:
            assert rows[f].dtype == arr[f].dtype
            assert np.array_equal(rows[f], arr[f][[1, 5]], equal_nan=True)


# ---------------------------------------------------------------- pre-write self-checks
def _broken(key, fn):
    arr = _chunk()
    arr = {k: v.copy() for k, v in arr.items()}
    fn(arr)
    return arr


@pytest.mark.parametrize("name,fn", [
    ("rejected_fail", lambda a: a["fail_prob"].__setitem__(0, 0.5)),
    ("rejected_rings", lambda a: a["fail_prob_rings"].__setitem__((0, 3), 0.5)),
    ("weight", lambda a: a["weight"].__setitem__(4, 2.0)),
    ("accepted_vs_layer", lambda a: a["accepted"].__setitem__(0, True)),
])
def test_invariants_refuse(name, fn):
    arr = _broken(name, fn)
    with pytest.raises(BS.StoreInvariantError):
        BS.check_chunk_invariants(arr, D.CIRCUIT_MIN_LAYER, 0)
    red = BS.WaveReducer()
    with pytest.raises(BS.StoreInvariantError):
        red.add(0, arr, "0" * 32, n_cap_hit=0)
    assert red.chunk_ids == [] and red.n_shots == 0          # an exception leaves no half chunk


def test_reducer_refuses_bad_input():
    red = BS.WaveReducer()
    arr = _chunk()
    with pytest.raises(BS.StoreInvariantError):
        red.add(1, arr, "0" * 32, n_cap_hit=0)                            # does not start at 0
    with pytest.raises(BS.StoreInvariantError):
        red.add(0, arr, "XYZ", n_cap_hit=0)                               # malformed digest
    with pytest.raises(BS.StoreInvariantError):
        red.add(0, arr, "0" * 32, n_cap_hit=0)                            # digest mismatch with content
    with pytest.raises(BS.StoreInvariantError):
        red.add(0, {k: v for k, v in arr.items() if k != "frame"}, "0" * 32, n_cap_hit=0)
    with pytest.raises(BS.StoreInvariantError):
        red.arrays()                                         # empty wave


# ---------------------------------------------------------------- round trip
def test_wave_reduced_roundtrip(tmp_path):
    red = BS.WaveReducer()
    chunks = [_chunk(seed=0), _chunk(k=8, acc_pos=(), seed=1), _chunk(seed=2, nonzero=(3,))]
    dgs = []
    for ci, arr in enumerate(chunks):
        _, dg = BS.serialize_chunk(arr)
        dgs.append(dg)
        red.add(ci, arr, dg, n_cap_hit=0)
    out = tmp_path / D.WAVE_REDUCED_NAME
    summ = red.write(out)
    z = np.load(out)
    assert int(z["n_shots"]) == 12 + 8 + 12 and int(z["n_accepted"]) == 8 == summ["n_accepted"]
    assert z["chunk_ids"].tolist() == [0, 1, 2]
    assert "chunk_md5" not in z.files
    assert z["chunk_digest"].dtype == np.dtype("S32") and [m.decode() for m in z["chunk_digest"]] == dgs
    assert z["first_layer_hist"].shape == (3, D.FIRST_LAYER_HIST_COLS)
    assert int(z["first_layer_hist"].sum()) == 32
    for k in ("hist_g_eff", "hist_g_eff_aug"):
        assert z[k].dtype == np.uint64 and z[k].shape == (D.HIST_NBINS,) and int(z[k].sum()) == 8
    assert z["rows_chunk"].tolist() == [0, 0, 2] and z["rows_index"].tolist() == [1, 5, 9]
    for f in CHUNK_FIELDS:
        assert f"rows_{f}" in z.files
    assert np.array_equal(z["rows_fail_prob"], np.concatenate(
        [chunks[0]["fail_prob"][[1, 5]], chunks[2]["fail_prob"][[9]]]))
    assert summ["n_rows"] == 3 and summ["n_chunks"] == 3
    assert z["n_cap_hit"].dtype == np.int64 and z["n_cap_hit"].shape == () and int(z["n_cap_hit"]) == 0
    assert summ["n_cap_hit"] == 0
    assert not list(tmp_path.glob("*.tmp.npz"))


def test_wave_reduced_bytes_atomic(tmp_path):
    red = BS.WaveReducer()
    arr = _chunk()
    red.add(0, arr, BS.chunk_digest(arr), n_cap_hit=0)
    p = tmp_path / D.WAVE_REDUCED_NAME
    red.write(p)
    buf = io.BytesIO(p.read_bytes())
    assert sorted(np.load(buf).files)[:3] == ["chunk_digest", "chunk_ids", "first_layer_hist"]


def test_wave_reduced_accepted_by_campaign_reader(tmp_path):
    """The wave file bench writes passes the campaign-side read self-check (campaign.common.check_wave_reduced)."""
    import inspect
    common = pytest.importorskip("route2production_gpu.campaign.common")
    if "chunk_digest" not in inspect.getsource(common.check_wave_reduced):
        pytest.skip("the campaign read side does not check chunk_digest")
    red = BS.WaveReducer()
    chunks = [_chunk(k=12, seed=0), _chunk(k=12, seed=1, nonzero=(1,)), _chunk(k=8, acc_pos=(2, 7), seed=2)]
    dgs = []
    for ci, arr in enumerate(chunks):
        dgs.append(BS.serialize_chunk(arr)[1])
        red.add(ci, arr, dgs[-1], n_cap_hit=ci)
    p = tmp_path / D.WAVE_REDUCED_NAME
    red.write(p)
    info, problems = common.check_wave_reduced(p, shots=32, chunk=12, min_layer=D.CIRCUIT_MIN_LAYER)
    assert problems == [], problems
    assert info["chunk_digest"] == dgs and info["n_accepted"] == 10 and info["n_rows"] == 4
    assert info["n_cap_hit"] == 0 + 1 + 2


# ---------------------------------------------------------------- n_cap_hit
def test_reducer_sums_n_cap_hit(tmp_path):
    red = BS.WaveReducer()
    chunks = [_chunk(seed=0), _chunk(seed=1), _chunk(k=8, acc_pos=(2, 7), seed=2)]
    for ci, (arr, nc) in enumerate(zip(chunks, (3, 0, 2))):
        red.add(ci, arr, BS.chunk_digest(arr), n_cap_hit=nc)
    assert red.n_cap_hit == 5
    p = tmp_path / D.WAVE_REDUCED_NAME
    assert red.write(p)["n_cap_hit"] == 5
    z = np.load(p)
    assert z["n_cap_hit"].dtype == np.int64 and int(z["n_cap_hit"]) == 5
    assert set(z.files) - {f"rows_{f}" for f in CHUNK_FIELDS} == {
        "n_shots", "n_accepted", "n_cap_hit", "chunk_ids", "chunk_digest", "first_layer_hist",
        "hist_g_eff", "hist_g_eff_aug", "rows_chunk", "rows_index"}


@pytest.mark.parametrize("bad", [-1, 5, 1.0, True, None])
def test_reducer_refuses_bad_n_cap_hit(bad):
    """n_cap_hit must be an integer with 0 <= n <= this chunk's accepted count (_chunk accepts 4 by default); an exception leaves no half chunk."""
    red = BS.WaveReducer()
    arr = _chunk()
    with pytest.raises(BS.StoreInvariantError):
        red.add(0, arr, BS.chunk_digest(arr), n_cap_hit=bad)
    assert red.chunk_ids == [] and red.n_cap_hit == 0
    red.add(0, arr, BS.chunk_digest(arr), n_cap_hit=4)       # the upper bound is allowed
    assert red.n_cap_hit == 4


def test_reducer_requires_n_cap_hit():
    red = BS.WaveReducer()
    arr = _chunk()
    with pytest.raises(TypeError):
        red.add(0, arr, BS.chunk_digest(arr))                # must be given explicitly; no silent 0
