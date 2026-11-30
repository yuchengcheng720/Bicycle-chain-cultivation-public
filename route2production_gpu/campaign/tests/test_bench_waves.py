# -*- coding: utf-8 -*-
"""Merging waves exactly as the bench writes them (manifest.identity = {algo_core, build}, the bench
result in _work/result.npz, no identity.json, no _COMPLETE): rollup (wave-file and chunk form) and
hieragg accept them, decide compatibility on the bench core (core_sha) and refuse a differing core,
a failed bench, a tampered core record or a missing identity.

Pure CPU: python -m pytest route2production_gpu/campaign/tests/test_bench_waves.py -q
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from route2production_gpu.campaign import common, hieragg, rollup
from route2production_gpu.campaign.tests import synth
from route2production_gpu.config import campaign as CC

SEED0 = synth.SYNTH_SEED_BASE


def _merge(roll: Path, waves, **kw) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = rollup.merge(roll, [str(w) for w in waves], **kw)
    return rc, buf.getvalue()


def _bench(root: Path, name: str, k: int, **kw) -> Path:
    return synth.synth_bench_wave(root / name, SEED0 + k, **kw)


def test_bench_layout_has_no_scheduler_records(tmp_path):
    w = _bench(tmp_path, "w0", 0)
    names = sorted(p.relative_to(w).as_posix() for p in w.rglob("*"))
    assert names == ["_work", "_work/result.npz", "manifest.json", "timing.jsonl", "wave_reduced.npz"]
    man = json.loads((w / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["identity"]) == {"algo_core", "build"}


def test_bench_waves_merge_and_settle(tmp_path):
    w0, w1 = _bench(tmp_path, "w0", 0), _bench(tmp_path, "w1", 1)
    roll = tmp_path / "R"
    rc, out = _merge(roll, [f"{w0}=0", f"{w1}=1"])
    assert rc == 0, out
    assert "scheduler" not in out
    assert (roll / "_COMPLETE").exists()
    man = json.loads((roll / "manifest.json").read_text(encoding="utf-8"))
    core = synth.synth_core(shots_per_chunk=64)
    assert man["identity"]["algo"] is None
    assert man["identity"]["algo_core"]["core_sha"] == core["core_sha"]
    assert [e["seed"] for e in man["campaign"]["waves"]] == [SEED0, SEED0 + 1]
    for tag in ("w0", "w1"):
        assert (roll / "waves" / tag / "result.npz").is_file()           # completion record kept
        assert not (roll / "waves" / tag / CC.WAVE_COMPLETE_MARKER).exists()
    # the merged directory is itself readable as a bench-core identity
    ident = common.manifest_identity(man, roll)
    assert ident["algo"] is None and common.identity_problems(ident) == []
    # re-entry with an already registered wave is a no-op
    rc2, out2 = _merge(roll, [f"{w0}=0"])
    assert rc2 == 0 and "already has _COMPLETE" in out2


def test_bench_waves_core_mismatch_refused(tmp_path):
    w0 = _bench(tmp_path, "w0", 0)
    w1 = _bench(tmp_path, "w1", 1, core=synth.synth_core(shots_per_chunk=64, package_code_sha="1" * 64))
    rc, out = _merge(tmp_path / "R", [w0, w1], do_settle=False)
    assert rc == 2
    assert "algo_core.package_code_sha" in out
    assert not (tmp_path / "R").exists()                                   # refused before writing anything


def test_bench_waves_core_mismatch_refused_on_reentry(tmp_path):
    w0 = _bench(tmp_path, "w0", 0)
    rc, out = _merge(tmp_path / "R", [w0], do_settle=False)
    assert rc == 0, out
    w1 = _bench(tmp_path, "w1", 1, core=synth.synth_core(shots_per_chunk=64, defaults={"SYNTH": 2}))
    rc, out = _merge(tmp_path / "R", [w1], do_settle=False)
    assert rc == 2 and "algo_core.defaults" in out


def test_failed_bench_refused(tmp_path):
    w0 = _bench(tmp_path, "w0", 0, passed=False)
    rc, out = _merge(tmp_path / "R", [w0], do_settle=False)
    assert rc == 2 and "pass = False" in out


def test_bench_result_shot_count_checked(tmp_path):
    w0 = _bench(tmp_path, "w0", 0, n_total=64)
    rc, out = _merge(tmp_path / "R", [w0], do_settle=False)
    assert rc == 2 and "n_total" in out


def test_missing_bench_result_refused(tmp_path):
    w0 = _bench(tmp_path, "w0", 0)
    (w0 / "_work" / "result.npz").unlink()
    rc, out = _merge(tmp_path / "R", [w0], do_settle=False)
    assert rc == 2 and "_COMPLETE" in out and "result.npz" in out


def test_tampered_core_refused(tmp_path):
    w0 = _bench(tmp_path, "w0", 0)
    man = json.loads((w0 / "manifest.json").read_text(encoding="utf-8"))
    man["identity"]["algo_core"]["shots_per_chunk"] = 128                  # edited without recomputing core_sha
    (w0 / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    rc, out = _merge(tmp_path / "R", [w0], do_settle=False)
    assert rc == 2 and "inconsistent" in out


def test_missing_identity_refused_without_scheduler_hint(tmp_path):
    w0 = _bench(tmp_path, "w0", 0)
    man = json.loads((w0 / "manifest.json").read_text(encoding="utf-8"))
    del man["identity"]["algo_core"]
    (w0 / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    rc, out = _merge(tmp_path / "R", [w0], do_settle=False)
    assert rc == 2 and "no algorithm identity record" in out
    assert "scheduler" not in out


def test_recorded_and_bench_waves_compare_on_core(tmp_path):
    """A wave with a full recorded A layer and a bench-only wave merge when their cores agree."""
    rec = synth.synth_reduced_wave(tmp_path / "rec", SEED0, 3, 64, algo=synth.synth_algo(shots_per_chunk=64))
    info, pr = common.check_wave_reduced(common.locate_in_run(rec, CC.WAVE_REDUCED_NAME),
                                         shots=192, chunk=64, min_layer=3)
    assert pr == []
    common.atomic_write_json(rec / CC.WAVE_COMPLETE_MARKER, {"wave_id": 0, "seed": SEED0,
                                                             "chunk_digest_sha": info["chunk_digest_sha"]})
    ok = _bench(tmp_path, "ok", 1)
    rc, out = _merge(tmp_path / "R1", [rec, ok], do_settle=False)
    assert rc == 0, out
    bad = _bench(tmp_path, "bad", 2, core=synth.synth_core(shots_per_chunk=64, package_code_sha="2" * 64))
    rc, out = _merge(tmp_path / "R2", [rec, bad], do_settle=False)
    assert rc == 2 and "algo_core.package_code_sha" in out


def test_bench_full_store_chunk_mode_and_hieragg(tmp_path):
    w0 = _bench(tmp_path, "w0", 0, store="full")
    w1 = _bench(tmp_path, "w1", 1, store="full")
    rc, out = _merge(tmp_path / "R", [w0, w1], do_settle=False, mode="chunks")
    assert rc == 0, out
    assert len(list((tmp_path / "R" / "chunks").glob("chunk_*.npz"))) == 6
    meta = json.loads(str(hieragg.build_partial(w0)["meta"]))
    assert meta["identity"]["core"]["core_sha"] == synth.synth_core(shots_per_chunk=64)["core_sha"]
    w2 = _bench(tmp_path, "w2", 2, store="full",
                core=synth.synth_core(shots_per_chunk=64, package_code_sha="3" * 64))
    rc, out = _merge(tmp_path / "R2", [w0, w2], do_settle=False, mode="chunks")
    assert rc == 2 and "algo_core.package_code_sha" in out
    failed = _bench(tmp_path, "w3", 3, store="full", passed=False)
    try:
        hieragg.build_partial(failed)
    except common.ChunkError as e:
        assert "pass = False" in str(e)
    else:
        raise AssertionError("hieragg accepted a wave whose bench reported a gate failure")


def test_result_file_is_plain_json(tmp_path):
    """The bench result is read without pickle (allow_pickle=False)."""
    w0 = _bench(tmp_path, "w0", 0)
    with np.load(w0 / "_work" / "result.npz", allow_pickle=False) as z:
        assert json.loads(str(z["__result__"]))["pass"] is True
