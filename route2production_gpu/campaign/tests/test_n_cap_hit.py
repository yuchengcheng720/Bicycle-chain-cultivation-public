# -*- coding: utf-8 -*-
"""Pure-CPU tests of the n_cap_hit passthrough: field validation on the wave-file read side,
the per-wave sum into the rollup manifest, and the per-sub-batch sum in decode_seam (fake service, no torch import).

Usage (from the repository root): python -m pytest route2production_gpu/campaign/tests/test_n_cap_hit.py -q
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from route2production_gpu.campaign import common, rollup
from route2production_gpu.campaign.tests import synth
from route2production_gpu.config import campaign as CC


def _wave(root: Path, name: str, seed: int, n_cap_hit: int) -> Path:
    d = synth.synth_reduced_wave(root / name, seed, 3, 64, algo=synth.synth_algo(shots_per_chunk=64),
                                 n_cap_hit=n_cap_hit)
    info, pr = common.check_wave_reduced(common.locate_in_run(d, CC.WAVE_REDUCED_NAME),
                                         shots=192, chunk=64, min_layer=3)
    assert pr == [], pr
    common.atomic_write_json(d / CC.WAVE_COMPLETE_MARKER, {"wave_id": seed - 646000000, "seed": seed,
                                                           "chunk_digest_sha": info["chunk_digest_sha"]})
    return d


def _rewrite(p: Path, **changes) -> None:
    with np.load(p, allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    for k, v in changes.items():
        if v is None:
            arr.pop(k)
        else:
            arr[k] = v
    np.savez(p, **arr)


def _check(d: Path):
    return common.check_wave_reduced(common.locate_in_run(d, CC.WAVE_REDUCED_NAME),
                                     shots=192, chunk=64, min_layer=3)


def test_check_reports_n_cap_hit(tmp_path):
    d = _wave(tmp_path, "w0", 646000000, 2)
    info, pr = _check(d)
    assert pr == [] and info["n_cap_hit"] == 2


@pytest.mark.parametrize("bad,needle", [
    (None, "missing fields"),
    (np.int32(1), "int64 scalar"),
    (np.array([1], np.int64), "int64 scalar"),
    (np.int64(-1), "out of range"),
    ("too_many", "out of range"),
])
def test_check_refuses_bad_n_cap_hit(tmp_path, bad, needle):
    d = _wave(tmp_path, "w0", 646000000, 0)
    p = common.locate_in_run(d, CC.WAVE_REDUCED_NAME)
    if isinstance(bad, str):
        with np.load(p) as z:
            bad = np.int64(int(z["n_accepted"]) + 1)
    _rewrite(p, n_cap_hit=bad)
    _, pr = _check(d)
    assert any(needle in x for x in pr), pr


def test_check_rows_include_acc_dets_packed(tmp_path):
    """rows_acc_dets_packed row count misaligned with rows_chunk -> error."""
    d = _wave(tmp_path, "w0", 646000000, 0)
    p = common.locate_in_run(d, CC.WAVE_REDUCED_NAME)
    with np.load(p) as z:
        a = z["rows_acc_dets_packed"]
    assert a.shape[0] > 0
    _rewrite(p, rows_acc_dets_packed=a[:-1])
    _, pr = _check(d)
    assert any("rows_* lengths disagree" in x for x in pr), pr


def test_rollup_sums_n_cap_hit_into_manifest(tmp_path):
    w0 = _wave(tmp_path, "w0", 646000000, 2)
    w1 = _wave(tmp_path, "w1", 646000001, 0)
    w2 = _wave(tmp_path, "w2", 646000002, 3)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = rollup.merge(tmp_path / "R", [(str(w), None) for w in (w0, w1, w2)], do_settle=False)
    assert rc == 0, buf.getvalue()
    man = json.loads((tmp_path / "R" / "manifest.json").read_text(encoding="utf-8"))
    assert [e["n_cap_hit"] for e in man["campaign"]["waves"]] == [2, 0, 3]
    assert man["campaign"]["n_cap_hit_total"] == 5
    reg = json.loads((tmp_path / "R" / "rollup.json").read_text(encoding="utf-8"))
    assert sorted(e["n_cap_hit"] for e in reg["waves"]) == [0, 2, 3]


# ---------------------------------------------------------------- decode_seam per-sub-batch sum (fake service)
class _FakeSvc:
    def __init__(self, caps):
        self.caps = list(caps)

    def decode(self, sub):
        n = sub.shape[0]
        return {"predicted": np.zeros((n, 20), np.uint8), "converged": np.ones(n, bool),
                "decode_ok": np.ones(n, bool), "iterations": np.zeros(n, np.int32),
                **{k: np.zeros(n) for k in ("gap", "g_eff", "gap_aug", "g_eff_aug", "q_balanced")},
                "n_cap_hit": self.caps.pop(0)}


def _backend(caps, sub_batch=4):
    from route2production_gpu.seam import decode_seam as DS
    b = object.__new__(DS.GpuDecodeBackend)         # bypass construction (gate records/GPU); test only the decode_batch bookkeeping
    b.svc, b.sub_batch = _FakeSvc(caps), sub_batch
    b.calls = b.rows = b.sub_batches = 0
    b.n_cap_hit = b.last_n_cap_hit = 0
    return b, DS


def test_seam_sums_n_cap_hit_over_sub_batches():
    from route2production_gpu.config import defaults as D
    b, DS = _backend([1, 0, 2, 3])
    res = b.decode_batch(np.zeros((10, D.NSYN), np.uint8))     # sub-batches 4+4+2
    assert set(res) == set(DS.OUT_FIELDS)                        # the nine contract fields unchanged
    assert b.last_n_cap_hit == 3 and b.n_cap_hit == 3
    b.decode_batch(np.zeros((3, D.NSYN), np.uint8))
    assert b.last_n_cap_hit == 3 and b.n_cap_hit == 6
    b.decode_batch(np.zeros((0, D.NSYN), np.uint8))              # empty batch: no service call, records 0
    assert b.last_n_cap_hit == 0 and b.n_cap_hit == 6


def test_seam_refuses_out_of_range_n_cap_hit():
    from route2production_gpu.config import defaults as D
    b, DS = _backend([5])
    with pytest.raises(DS.SeamDecodeError):
        b.decode_batch(np.zeros((4, D.NSYN), np.uint8))
